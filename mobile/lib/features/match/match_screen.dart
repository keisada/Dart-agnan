import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../dart_api.dart';
import '../calibration_screen.dart';
import '../camera/board_frame.dart';
import '../camera/board_photo.dart';
import '../camera/detection_config.dart';
import '../camera/presentation/board_photo_view.dart';
import '../camera/presentation/live_board_camera.dart';
import 'dart_match.dart';

enum _ScanKind {
  changed,
  periodic,
  requested,
  clearing,
  diagnostic;

  bool get readOnly => this == diagnostic;
}

enum _DetectionStage {
  waitingForDart,
  motionDetected,
  waitingForStability,
  detectingDart,
  dartConfirmed,
  waitingForDartRemoval,
}

typedef _BoardScan = ({BoardFrame frame, _ScanKind kind});
typedef _ProposedHit = ({
  ThrowAnalysis analysis,
  BoardPhoto photo,
  DartThrow dart,
});

class MatchScreen extends StatefulWidget {
  const MatchScreen({
    super.key,
    required this.api,
    required this.cameraBuilder,
    required this.calibration,
    required this.startingScore,
    required this.doubleOut,
  });

  final DartApi api;
  final BoardCameraBuilder cameraBuilder;
  final LiveCalibration calibration;
  final int startingScore;
  final bool doubleOut;

  @override
  State<MatchScreen> createState() => _MatchScreenState();
}

class _MatchScreenState extends State<MatchScreen> {
  late final _match = DartMatch(
    widget.startingScore,
    doubleOut: widget.doubleOut,
  );
  late LiveCalibration _calibration = widget.calibration;
  late BoardFrame _baseline = _calibration.emptyBoard;
  late final Timer _periodicScan;
  BoardFrame? _latest;
  BoardFrame? _lastSubmitted;
  BoardSignature? _dismissed;
  _BoardScan? _review;
  _ProposedHit? _proposal;
  bool _scoring = false;
  bool _editing = false;
  bool _calibrating = false;
  _DetectionStage _stage = _DetectionStage.waitingForDart;
  int _ambiguousScans = 0;
  _BoardScan? _unresolvedScan;
  String? _error;
  String? _feedback;
  String? _lastTurn;
  BoardClearStatus? _clearStatus;

  bool get _waitingForClear => _stage == _DetectionStage.waitingForDartRemoval;

  @override
  void initState() {
    super.initState();
    _periodicScan = Timer.periodic(
      DetectionConfig.periodicInterval,
      (_) => _checkLatest(),
    );
  }

  @override
  void dispose() {
    _periodicScan.cancel();
    super.dispose();
  }

  bool _looksClearedMidTurn(BoardFrame frame) {
    final empty = _calibration.emptyBoard.signature;
    return _baseline.signature.changeFrom(empty) >= DetectionConfig.newChange &&
        frame.signature.changeFrom(empty) < DetectionConfig.newChange;
  }

  bool _matchesDismissed(BoardFrame frame) {
    final dismissed = _dismissed;
    return dismissed != null &&
        frame.signature.changeFrom(dismissed) < DetectionConfig.newChange;
  }

  void _trace(String step, String message) {
    DetectionConfig.log(
      step,
      '$message stage=${_stage.name}, scoring=$_scoring.',
    );
  }

  String? _blockedScan() {
    if (!mounted) return 'ekran został zamknięty';
    if (_scoring) return 'analiza już trwa';
    if (_editing) return 'trwa ręczna korekta';
    if (_calibrating) return 'trwa kalibracja';
    if (_review != null) return 'trafienie czeka na decyzję';
    if (_match.winner != null) return 'mecz został zakończony';
    return null;
  }

  void _onFrame(BoardFrame frame) {
    if (_calibrating || _match.winner != null) return;
    if (_latest == null) {
      setState(() => _latest = frame);
    } else {
      _latest = frame;
    }

    final change = frame.signature.changeFrom(_baseline.signature);
    _trace(
      'onFrame',
      'Klatka ${frame.logId}, stable=${frame.isStable}, zmiana=${DetectionConfig.percent(change)}.',
    );
    final blocked = _blockedScan();
    if (blocked != null || _waitingForClear) {
      _trace(
        'onFrame',
        'Pominięto: ${blocked ?? 'oczekiwanie na opróżnienie tarczy'}.',
      );
      return;
    }
    if (!frame.isStable) {
      _setStage(
        frame.stableSampleCount == 1
            ? _DetectionStage.motionDetected
            : _DetectionStage.waitingForStability,
      );
      return;
    }
    if (_stage == _DetectionStage.motionDetected ||
        _stage == _DetectionStage.waitingForStability) {
      _setStage(_DetectionStage.waitingForDart);
    }

    final submitted = _lastSubmitted;
    if (change < DetectionConfig.newChange ||
        change > DetectionConfig.largeChange ||
        _matchesDismissed(frame) ||
        _looksClearedMidTurn(frame) ||
        (submitted != null &&
            frame.signature.changeFrom(submitted.signature) <
                DetectionConfig.newChange)) {
      return;
    }
    unawaited(_analyze(frame, _ScanKind.changed));
  }

  void _checkLatest({bool requested = false}) {
    final frame = _latest;
    final blocked = _blockedScan();
    if (frame == null || blocked != null) {
      _trace(
        'checkLatest',
        'Pominięto: ${blocked ?? 'kamera nie przekazała klatki'}.',
      );
      return;
    }
    if (_waitingForClear && !frame.isStable) {
      _trace('clear', 'Klatka ${frame.logId} jest jeszcze niestabilna.');
      if (requested) {
        setState(
          () => _feedback = 'Poczekaj, aż obraz tarczy się ustabilizuje.',
        );
      }
      return;
    }
    if (!requested &&
        (!frame.isStable ||
            identical(frame, _lastSubmitted) ||
            _matchesDismissed(frame) ||
            (!_waitingForClear && _looksClearedMidTurn(frame)))) {
      return;
    }

    final kind = requested ? _ScanKind.requested : _ScanKind.periodic;
    unawaited(_analyze(frame, _waitingForClear ? _ScanKind.clearing : kind));
  }

  void _diagnoseCurrentFrame() {
    final frame = _latest;
    final blocked = _blockedScan();
    if (frame == null || blocked != null) {
      final reason = blocked ?? 'kamera nie przekazała klatki';
      _trace('diagnostic', 'Nie wysłano próby: $reason.');
      if (mounted) setState(() => _error = 'Diagnostyka · $reason.');
      return;
    }
    unawaited(_analyze(frame, _ScanKind.diagnostic));
  }

  void _setStage(_DetectionStage stage) {
    if (!_waitingForClear && !_scoring && _stage != stage) {
      _trace('state', '${_stage.name} → ${stage.name}');
      setState(() => _stage = stage);
    }
  }

  Future<void> _analyze(BoardFrame frame, _ScanKind kind) async {
    final blocked = _blockedScan();
    if (blocked != null) {
      _trace('score', 'Nie rozpoczęto: $blocked.');
      return;
    }

    final scan = (frame: frame, kind: kind);
    if (!kind.readOnly) _lastSubmitted = frame;
    setState(() {
      _scoring = true;
      if (!_waitingForClear) _stage = _DetectionStage.detectingDart;
      _error = null;
    });
    try {
      final reference = _calibration.reference;
      if (kind == _ScanKind.clearing) {
        final current = await frame.photo();
        if (!mounted) return;
        final clear = await widget.api.checkClear(
          calibration: reference,
          current: current,
        );
        if (!mounted) return;
        _applyClear(frame, clear.status, clear.reason);
        return;
      }

      final before = identical(_baseline, _calibration.emptyBoard)
          ? reference.photo
          : await _baseline.photo();
      final after = await frame.photo();
      if (!mounted) return;

      _trace(
        'score',
        'Wysyłam jedną parę before/after, klatka ${frame.logId}, tryb ${kind.name}.',
      );
      final result = await widget.api.score(
        calibration: reference,
        before: before,
        after: after,
      );
      if (!mounted) return;
      _trace(
        'score',
        'Klatka ${frame.logId}: ${result.status}, powód=${result.reason}, pole=${result.field}.',
      );
      _applyResult(scan, result, after);
    } catch (error, stack) {
      _trace('score', 'Wyjątek dla klatki ${frame.logId}: $error\n$stack');
      if (!mounted) return;
      final message = switch (error) {
        DartApiException(:final message) ||
        FormatException(:final message) => message,
        _ => 'Błąd przetwarzania klatki kamery.',
      };
      setState(() => _error = message);
    } finally {
      if (mounted) {
        setState(() {
          _scoring = false;
          if (_stage == _DetectionStage.detectingDart) {
            _stage = _DetectionStage.waitingForDart;
          }
        });
      }
    }
  }

  void _applyResult(_BoardScan scan, ThrowAnalysis result, BoardPhoto photo) {
    if (scan.kind.readOnly) {
      final detail = result.field ?? result.reason ?? result.status;
      setState(() => _feedback = 'Diagnostyka · odpowiedź serwera: $detail');
      return;
    }
    final points = result.score;
    if (points != null &&
        DartThrow.isValidScore(points) &&
        (!result.isDouble || DartThrow.canBeDouble(points))) {
      final dart = DartThrow(points, isDouble: result.isDouble);
      if (result.tipSource != 'model' ||
          result.boardHit == null ||
          (result.confidence ?? 0) < DetectionConfig.minAutomaticConfidence) {
        _hold(
          scan,
          'Sprawdź wykryte pole ${result.field ?? 'na tarczy'}.',
          proposal: (analysis: result, photo: photo, dart: dart),
        );
      } else {
        _record(dart, scan.frame, field: result.field);
      }
      return;
    }

    if (result.status == 'noNewDart') {
      setState(() {
        _unresolvedScan = null;
        _ambiguousScans = 0;
        _feedback = 'Analiza nie znalazła nowej lotki.';
      });
    } else if (result.reason == 'largeImageChange' ||
        result.reason == 'alignmentFailed') {
      setState(() => _feedback = _reviewMessage(result.reason));
    } else {
      final previous = _unresolvedScan?.frame.signature;
      if (previous == null ||
          scan.frame.signature.changeFrom(previous) >=
              DetectionConfig.stableDrift) {
        _ambiguousScans = 0;
      }
      _unresolvedScan = scan;
      _ambiguousScans++;
      if (_ambiguousScans >= DetectionConfig.maxUncertainScans ||
          scan.kind == _ScanKind.requested) {
        _hold(scan, _reviewMessage(result.reason));
      } else {
        setState(
          () => _feedback = 'Niepewne położenie grotu. Możesz ponowić analizę lub wpisać wynik ręcznie.',
        );
      }
    }
  }

  String _reviewMessage(String? reason) => switch (reason) {
    'insufficientOverlap' =>
      'Kadr zmienił się od kalibracji. Ustaw telefon ponownie.',
    'largeImageChange' => 'Kadr mocno się zmienił. Ustaw telefon nieruchomo.',
    'multipleCandidateTips' => 'Wykryto kilka możliwych grotów.',
    'alignmentFailed' =>
      'Nie udało się wyrównać obrazu. Ustaw telefon nieruchomo.',
    'awaitingStableTip' =>
      'Nie udało się potwierdzić grotu. Ponów analizę lub wpisz wynik ręcznie.',
    'cameraMoved' => 'Sprawdź położenie tarczy i ponów analizę.',
    'tipDisagreement' =>
      'Model i analiza obrazu wskazały różne pola. Sprawdź lotkę.',
    _ => 'Położenie grotu jest niepewne.',
  };

  void _hold(_BoardScan scan, String error, {_ProposedHit? proposal}) {
    setState(() {
      _review = scan;
      _proposal = proposal;
      _error = error;
    });
  }

  void _resolveReview({required bool retry}) {
    final scan = _review;
    if (scan == null || _scoring) return;
    setState(() {
      if (retry) {
        _lastSubmitted = null;
        _ambiguousScans = 0;
        _unresolvedScan = null;
      } else {
        _dismissed = scan.frame.signature;
        _unresolvedScan = null;
        _ambiguousScans = 0;
      }
      _review = null;
      _proposal = null;
      _error = null;
    });
    if (retry) _checkLatest(requested: true);
  }

  void _acceptProposal() {
    final proposal = _proposal;
    final scan = _review;
    if (_scoring || proposal == null || scan == null) return;
    _record(proposal.dart, scan.frame, field: proposal.analysis.field);
  }

  Future<void> _editScore() async {
    if (_editing || _scoring || _waitingForClear) return;
    final frame = _review?.frame ?? _latest ?? _baseline;
    setState(() => _editing = true);
    final dart = await showDialog<DartThrow>(
      context: context,
      builder: (context) => const _ManualScoreDialog(),
    );
    if (!mounted) return;
    setState(() => _editing = false);
    if (dart != null) _record(dart, frame);
  }

  void _record(DartThrow dart, BoardFrame frame, {String? field}) {
    setState(() {
      final player = _match.player;
      final previous = _match.remainingFor(player);
      final outcome = _match.record(dart);
      _baseline = frame;
      _dismissed = null;
      _unresolvedScan = null;
      _ambiguousScans = 0;
      _review = null;
      _proposal = null;
      _error = null;
      _feedback = field == null
          ? 'Lotka doliczona do kolejki.'
          : 'Zaliczono $field · ${dart.points} pkt.';
      if (outcome == TurnOutcome.continuing) {
        _stage = _DetectionStage.dartConfirmed;
        return;
      }

      final scored = previous - _match.remainingFor(player);
      _lastTurn = switch (outcome) {
        TurnOutcome.bust => 'Gracz ${player + 1} ma bust. Wynik bez zmian.',
        _ => 'Gracz ${player + 1} zdobył $scored pkt w kolejce.',
      };
      if (outcome == TurnOutcome.won) return;

      _stage = _DetectionStage.waitingForDartRemoval;
      _clearStatus = null;
      _feedback = null;
    });
  }

  bool _isCurrentStableFrame(BoardFrame frame) {
    final latest = _latest;
    return frame.isStable &&
        latest != null &&
        latest.isStable &&
        latest.signature.changeFrom(frame.signature) <
            DetectionConfig.newChange;
  }

  void _applyClear(BoardFrame frame, BoardClearStatus status, String reason) {
    _trace('clear', 'Klatka ${frame.logId}: ${status.name}, powód=$reason.');
    setState(() {
      _clearStatus = status;
      switch (status) {
        case BoardClearStatus.empty:
          if (_isCurrentStableFrame(frame)) {
            _startNextTurn(frame);
          } else {
            _clearStatus = null;
            _trace('clear', 'Ponawiam po zmianie obrazu podczas sprawdzania.');
            _feedback = 'Obraz się zmienił. Sprawdzę tarczę ponownie.';
          }
        case BoardClearStatus.occupied:
          _feedback = 'Na tarczy nadal widać lotkę.';
        case BoardClearStatus.uncertain:
          _feedback = switch (reason) {
            'alignmentFailed' || 'insufficientOverlap' =>
              'Nie udało się potwierdzić kadru pustej tarczy.',
            _ => 'Kamera nie potwierdziła opróżnienia tarczy.',
          };
      }
    });
  }

  Future<void> _confirmEmptyBoard() async {
    if (!_waitingForClear ||
        _blockedScan() != null ||
        _clearStatus != BoardClearStatus.uncertain) {
      return;
    }
    final frame = _latest;
    if (frame == null || !_isCurrentStableFrame(frame)) {
      setState(() => _feedback = 'Poczekaj, aż obraz tarczy się ustabilizuje.');
      return;
    }
    setState(() => _editing = true);
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Czy tarcza jest pusta?'),
        content: const Text('Upewnij się, że wszystkie lotki zostały wyjęte.'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Anuluj'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Tarcza jest pusta'),
          ),
        ],
      ),
    );
    if (!mounted) return;
    setState(() {
      _editing = false;
      if (confirmed == true) {
        if (_isCurrentStableFrame(frame)) {
          _trace(
            'clear',
            'Użytkownik potwierdził pustą tarczę dla klatki ${frame.logId}.',
          );
          _startNextTurn(frame);
        } else {
          _trace('clear', 'Odrzucono ręczne potwierdzenie. Obraz się zmienił.');
          _feedback = 'Obraz się zmienił. Sprawdź tarczę ponownie.';
        }
      }
    });
  }

  void _startNextTurn(BoardFrame frame) {
    _baseline = frame;
    _lastSubmitted = frame;
    _dismissed = null;
    _clearStatus = null;
    _stage = _DetectionStage.waitingForDart;
    _feedback = null;
  }

  Future<void> _recalibrate() async {
    if (_scoring || _editing || _calibrating) return;
    setState(() => _calibrating = true);
    await WidgetsBinding.instance.endOfFrame;
    if (!mounted) return;
    final calibration = await Navigator.push<LiveCalibration>(
      context,
      MaterialPageRoute(
        builder: (_) => CalibrationScreen(
          api: widget.api,
          cameraBuilder: widget.cameraBuilder,
        ),
      ),
    );
    if (!mounted) return;
    setState(() {
      _calibrating = false;
      if (calibration != null) {
        _calibration = calibration;
        _latest = null;
        _unresolvedScan = null;
        _ambiguousScans = 0;
        _lastSubmitted = null;
        _review = null;
        _proposal = null;
        _error = null;
        _startNextTurn(calibration.emptyBoard);
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final winner = _match.winner;
    final proposal = _proposal;
    return Scaffold(
      appBar: AppBar(
        title: Text(
          winner == null ? 'Rozgrywka ${widget.startingScore}' : 'Koniec meczu',
        ),
        actions: [
          if (winner == null)
            IconButton(
              onPressed: _scoring || _editing || _calibrating
                  ? null
                  : _recalibrate,
              tooltip: 'Kalibruj ponownie',
              icon: const Icon(Icons.center_focus_strong),
            ),
        ],
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  for (var index = 0; index < 2; index++)
                    Expanded(
                      child: Card(
                        color: _match.player == index
                            ? Theme.of(context).colorScheme.primaryContainer
                            : null,
                        child: Padding(
                          padding: const EdgeInsets.all(16),
                          child: Column(
                            children: [
                              Text('Gracz ${index + 1}'),
                              Text(
                                '${_match.remainingFor(index)} pkt',
                                style: Theme.of(context)
                                    .textTheme
                                    .headlineSmall,
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                ],
              ),
              if (_lastTurn case final String message) Text(message),
              const SizedBox(height: 12),
              if (winner != null) ...[
                Text(
                  'Wygrywa gracz ${winner + 1}',
                  style: Theme.of(context).textTheme.headlineMedium,
                ),
                FilledButton(
                  onPressed: () =>
                      Navigator.popUntil(context, (route) => route.isFirst),
                  child: const Text('Wróć do menu'),
                ),
              ] else ...[
                Text(
                  'Gracz ${_match.player + 1} · Lotka ${_match.dartsThrown + 1}/3',
                ),
                const SizedBox(height: 8),
                SizedBox(
                  height: (MediaQuery.sizeOf(context).height * 0.4).clamp(
                    150,
                    440,
                  ),
                  child: ColoredBox(
                    color: Colors.black,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        Center(child: widget.cameraBuilder(_onFrame)),
                        if (proposal != null && !_calibrating)
                          BoardPhotoView(
                            photo: proposal.photo,
                            markers: [
                              if (proposal.analysis.imageHit
                                  case final Offset point)
                                (point: point, label: '×'),
                            ],
                          ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 8),
                if (_scoring) ...[
                  const LinearProgressIndicator(),
                  const Text('Sprawdzam tarczę…'),
                ],
                if (_waitingForClear)
                  const Text(
                    'Wyjmij lotki. Kamera wznowi liczenie po opróżnieniu tarczy.',
                  ),
                if (_waitingForClear)
                  TextButton(
                    onPressed: _scoring || _latest == null
                        ? null
                        : () => _checkLatest(requested: true),
                    child: const Text('Sprawdź pustą tarczę'),
                  ),
                if (_waitingForClear &&
                    _clearStatus == BoardClearStatus.uncertain)
                  TextButton(
                    onPressed: _scoring || _editing ? null : _confirmEmptyBoard,
                    child: const Text('Potwierdź pustą tarczę'),
                  ),
                if (DetectionConfig.diagnostics)
                  TextButton(
                    onPressed: _diagnoseCurrentFrame,
                    child: const Text('Diagnostyka · wyślij klatkę'),
                  ),
                if (_error case final String error)
                  Text(
                    error,
                    style: TextStyle(
                      color: Theme.of(context).colorScheme.error,
                    ),
                  )
                else if (!_scoring)
                  if (_feedback case final String feedback)
                    Text(feedback)
                  else if (!_waitingForClear)
                    Text(
                      _latest == null ? 'Czekam na pierwszą klatkę z kamery…' : 'Czekam na lotkę. Punkty zapiszą się po trzecim rzucie.',
                    ),
                if (!_waitingForClear)
                  Wrap(
                    spacing: 8,
                    children: [
                      if (_review != null) ...[
                        if (proposal != null)
                          FilledButton(
                            onPressed: _scoring || _editing
                                ? null
                                : _acceptProposal,
                            child: Text(
                              'Potwierdź ${proposal.analysis.field ?? 'trafienie'}',
                            ),
                          ),
                        TextButton(
                          onPressed: _scoring
                              ? null
                              : () => _resolveReview(retry: true),
                          child: const Text('Ponów analizę'),
                        ),
                        TextButton(
                          onPressed: _scoring
                              ? null
                              : () => _resolveReview(retry: false),
                          child: const Text('Pomiń zmianę'),
                        ),
                      ] else ...[
                        TextButton(
                          onPressed:
                              _scoring ||
                                  _editing ||
                                  _calibrating ||
                                  _latest == null
                              ? null
                              : () => _checkLatest(requested: true),
                          child: const Text('Sprawdź tarczę'),
                        ),
                        OutlinedButton(
                          onPressed: _scoring || _editing || _calibrating
                              ? null
                              : () => _record(const DartThrow(0), _baseline),
                          child: const Text('Dodaj pudło'),
                        ),
                      ],
                      TextButton(
                        onPressed: _scoring || _editing || _calibrating
                            ? null
                            : _editScore,
                        child: const Text('Wpisz wynik ręcznie'),
                      ),
                    ],
                  ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _ManualScoreDialog extends StatefulWidget {
  const _ManualScoreDialog();

  @override
  State<_ManualScoreDialog> createState() => _ManualScoreDialogState();
}

class _ManualScoreDialogState extends State<_ManualScoreDialog> {
  final _form = GlobalKey<FormState>();
  final _points = TextEditingController();
  bool _double = false;

  @override
  void dispose() {
    _points.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final points = int.tryParse(_points.text);
    final canBeDouble = points != null && DartThrow.canBeDouble(points);
    return AlertDialog(
      title: const Text('Wynik ręczny'),
      content: Form(
        key: _form,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            TextFormField(
              controller: _points,
              autofocus: true,
              keyboardType: TextInputType.number,
              inputFormatters: [
                FilteringTextInputFormatter.digitsOnly,
                LengthLimitingTextInputFormatter(2),
              ],
              decoration: const InputDecoration(labelText: 'Punkty za lotkę'),
              onChanged: (_) => setState(() => _double = false),
              validator: (value) {
                final number = int.tryParse(value ?? '');
                return number != null && DartThrow.isValidScore(number)
                    ? null
                    : 'Podaj możliwy wynik jednej lotki (0–60).';
              },
            ),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Pole double'),
              value: points == 50 || _double,
              onChanged: canBeDouble && points != 50
                  ? (value) => setState(() => _double = value)
                  : null,
            ),
          ],
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(context),
          child: const Text('Anuluj'),
        ),
        FilledButton(
          onPressed: () {
            if (!_form.currentState!.validate()) return;
            final value = int.parse(_points.text);
            Navigator.pop(
              context,
              DartThrow(value, isDouble: value == 50 || _double),
            );
          },
          child: const Text('Użyj wyniku'),
        ),
      ],
    );
  }
}
