import 'dart:async';
import 'dart:collection';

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

enum _ScanKind { changed, periodic, requested, clearing }

enum _DetectionStage {
  waitingForDart,
  motionDetected,
  waitingForStability,
  detectingDart,
  dartConfirmed,
  waitingForDartRemoval,
}

typedef _BoardScan = ({
  BoardFrame frame,
  List<BoardFrame> supporting,
  _ScanKind kind,
});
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
  late BoardSignature _lastQueued = _baseline.signature;
  final _queue = Queue<_BoardScan>();
  final _scoredHits = <Offset>[];
  final _stableFrames = <BoardFrame>[];
  late final Timer _periodicScan;
  BoardFrame? _latest;
  BoardFrame? _lastSubmitted;
  BoardSignature? _dismissed;
  _BoardScan? _review;
  _ProposedHit? _proposal;
  bool _scoring = false;
  bool _editing = false;
  bool _calibrating = false;
  bool _needsCalibration = false;
  _DetectionStage _stage = _DetectionStage.waitingForDart;
  int _ambiguousScans = 0;
  _BoardScan? _unresolvedScan;
  String? _error;
  String? _feedback;
  String? _lastTurn;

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

  void _onFrame(BoardFrame frame) {
    if (_calibrating || _match.winner != null || _needsCalibration) return;
    final source = _calibration.emptyBoard.cameraFrame;
    if (source != null && frame.cameraFrame != source) {
      _requireCalibration();
      return;
    }
    final firstFrame = _latest == null;
    _latest = frame;
    if (firstFrame) setState(() {});
    if (!frame.isStable) {
      _stableFrames.clear();
      _setStage(_DetectionStage.motionDetected);
      return;
    }
    if (_stableFrames.isNotEmpty &&
        frame.signature.changeFrom(_stableFrames.first.signature) >=
            DetectionConfig.stableDrift) {
      _stableFrames.clear();
    }
    if (_stableFrames.length == DetectionConfig.stableSamples) {
      _stableFrames.removeAt(0);
    }
    _stableFrames.add(frame);
    if (_stableFrames.length < DetectionConfig.stableSamples) {
      if (_stage == _DetectionStage.motionDetected) {
        _setStage(_DetectionStage.waitingForStability);
      }
      return;
    }
    if (_stage == _DetectionStage.waitingForStability ||
        _stage == _DetectionStage.motionDetected) {
      _setStage(_DetectionStage.waitingForDart);
    }
    if (_waitingForClear ||
        _queue.length >= 6 ||
        _matchesDismissed(frame) ||
        _looksClearedMidTurn(frame) ||
        frame.signature.changeFrom(_lastQueued) < DetectionConfig.newChange ||
        frame.signature.changeFrom(_baseline.signature) >
            DetectionConfig.largeChange) {
      return;
    }

    _lastQueued = frame.signature;
    _enqueue(frame, _ScanKind.changed);
  }

  void _checkLatest({bool requested = false}) {
    final frame = _latest;
    if (frame == null ||
        _stableFrames.length < DetectionConfig.stableSamples ||
        _needsCalibration ||
        _scoring ||
        _editing ||
        _calibrating ||
        _review != null ||
        _queue.isNotEmpty ||
        _match.winner != null ||
        (!_waitingForClear && _looksClearedMidTurn(frame)) ||
        (!requested &&
            (identical(frame, _lastSubmitted) || _matchesDismissed(frame)))) {
      return;
    }

    final kind = requested ? _ScanKind.requested : _ScanKind.periodic;
    _enqueue(frame, _waitingForClear ? _ScanKind.clearing : kind);
  }

  void _enqueue(BoardFrame frame, _ScanKind kind) {
    _lastSubmitted = frame;
    final earlier = _stableFrames.take(_stableFrames.length - 1).toList();
    _queue.addLast((frame: frame, supporting: earlier, kind: kind));
    unawaited(_scoreQueue());
  }

  void _setStage(_DetectionStage stage) {
    if (!_waitingForClear && !_scoring && _stage != stage) {
      setState(() => _stage = stage);
    }
  }

  void _requireCalibration() {
    setState(() {
      _needsCalibration = true;
      _queue.clear();
      _stableFrames.clear();
      _review = null;
      _proposal = null;
      _error = 'Zmieniono położenie lub konfigurację kamery. Wykonaj ponowną kalibrację.';
    });
  }

  Future<void> _scoreQueue() async {
    if (_scoring ||
        _editing ||
        _calibrating ||
        _review != null ||
        _queue.isEmpty ||
        _match.winner != null) {
      return;
    }

    setState(() {
      _scoring = true;
      if (!_waitingForClear) _stage = _DetectionStage.detectingDart;
      _error = null;
    });
    try {
      while (_queue.isNotEmpty && _review == null) {
        final scan = _queue.removeFirst();
        final (frame: frame, supporting: supporting, kind: kind) = scan;
        final unresolved = _unresolvedScan;
        if (unresolved != null &&
            kind == _ScanKind.changed &&
            frame.signature.changeFrom(unresolved.frame.signature) >=
                DetectionConfig.stableDrift) {
          _queue.addFirst(scan);
          _hold(
            unresolved,
            'Przed kolejnym rzutem rozstrzygnij poprzednie trafienie.',
          );
          break;
        }
        if (kind == _ScanKind.changed &&
            (_matchesDismissed(frame) ||
                frame.signature.changeFrom(_baseline.signature) <
                    DetectionConfig.newChange)) {
          continue;
        }

        try {
          final reference = _calibration.reference;
          final before =
              kind == _ScanKind.clearing ||
                  identical(_baseline, _calibration.emptyBoard)
              ? reference.photo
              : await _baseline.photo();
          final after = await frame.photo();
          final earlier = await Future.wait(
            supporting.map((frame) => frame.photo()),
          );
          if (!mounted || _needsCalibration) return;
          final result = await widget.api.score(
            calibration: reference,
            before: before,
            after: after,
            additionalFrames: earlier,
          );
          if (!mounted || _needsCalibration) return;

          _applyResult(scan, result, after);
        } on DartApiException catch (error) {
          if (!mounted) return;
          if (error.statusCode == 409) {
            _requireCalibration();
          } else {
            _scanFailed(scan, error.message);
          }
        } on FormatException catch (error) {
          if (!mounted) return;
          _scanFailed(scan, error.message);
        }
      }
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
    if (result.reason == 'cameraMoved') {
      _requireCalibration();
      return;
    }
    if (scan.kind == _ScanKind.clearing) {
      if (result.status == 'noNewDart') {
        setState(() => _startNextTurn(scan.frame));
      } else if (result.status == 'uncertain') {
        setState(() => _feedback = _reviewMessage(result.reason));
      } else {
        setState(() => _feedback = null);
      }
      return;
    }

    final points = result.score;
    if (points != null &&
        DartThrow.isValidScore(points) &&
        (!result.isDouble || DartThrow.canBeDouble(points))) {
      final hit = result.boardHit;
      if (hit != null &&
          _scoredHits.any(
            (scored) =>
                (scored - hit).distance <=
                DetectionConfig.normalizedRepeatRadius,
          )) {
        setState(
          () => _feedback = 'Grot pokrywa się z wcześniej zaliczoną lotką.',
        );
        return;
      }

      final dart = DartThrow(points, isDouble: result.isDouble);
      final newStableChange =
          scan.frame.isStable &&
          scan.frame.signature.changeFrom(_baseline.signature) >=
              DetectionConfig.newChange;
      if (result.tipSource != 'model' ||
          hit == null ||
          result.confirmedFrames < DetectionConfig.minConfirmedFrames ||
          (result.confidence ?? 0) < DetectionConfig.minAutomaticConfidence ||
          (_match.dartsThrown > 0 && !newStableChange)) {
        _hold(
          scan,
          'Sprawdź wykryte pole ${result.field ?? 'na tarczy'}.',
          proposal: (analysis: result, photo: photo, dart: dart),
        );
      } else {
        _record(dart, scan.frame, hit: hit, field: result.field);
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
          () => _feedback = 'Sprawdzam położenie grotu na kolejnych klatkach.',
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
    'tipDisagreement' =>
      'Model i analiza obrazu wskazały różne pola. Sprawdź lotkę.',
    _ => 'Położenie grotu jest niepewne.',
  };

  void _scanFailed(_BoardScan scan, String error) {
    if (scan.kind == _ScanKind.periodic || scan.kind == _ScanKind.clearing) {
      setState(() => _error = error);
    } else {
      _hold(scan, error);
    }
  }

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
    if (retry && _queue.isEmpty) {
      _checkLatest(requested: true);
    } else {
      unawaited(_scoreQueue());
    }
  }

  void _acceptProposal() {
    final proposal = _proposal;
    final scan = _review;
    if (_scoring || proposal == null || scan == null) return;
    _record(
      proposal.dart,
      scan.frame,
      hit: proposal.analysis.boardHit,
      field: proposal.analysis.field,
    );
    unawaited(_scoreQueue());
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
    if (dart != null) _record(dart, frame, hit: _proposal?.analysis.boardHit);
    unawaited(_scoreQueue());
  }

  void _record(DartThrow dart, BoardFrame frame, {Offset? hit, String? field}) {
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
      if (hit != null) _scoredHits.add(hit);
      _feedback = field == null
          ? 'Lotka doliczona do kolejki.'
          : 'Zaliczono $field · ${dart.points} pkt.';
      if (outcome == TurnOutcome.continuing) {
        _stage = _DetectionStage.dartConfirmed;
        return;
      }

      _queue.clear();
      final scored = previous - _match.remainingFor(player);
      _lastTurn = switch (outcome) {
        TurnOutcome.bust => 'Gracz ${player + 1} ma bust. Wynik bez zmian.',
        _ => 'Gracz ${player + 1} zdobył $scored pkt w kolejce.',
      };
      if (outcome == TurnOutcome.won) return;

      _stage = _DetectionStage.waitingForDartRemoval;
      _feedback = null;
    });
  }

  void _startNextTurn(BoardFrame frame) {
    _baseline = frame;
    _lastQueued = frame.signature;
    _dismissed = null;
    _scoredHits.clear();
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
        _needsCalibration = false;
        _unresolvedScan = null;
        _ambiguousScans = 0;
        _stableFrames.clear();
        _lastSubmitted = null;
        _queue.clear();
        _review = null;
        _proposal = null;
        _error = null;
        _startNextTurn(calibration.emptyBoard);
      }
    });
    unawaited(_scoreQueue());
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
                                  _needsCalibration ||
                                  _stableFrames.length <
                                      DetectionConfig.stableSamples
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
