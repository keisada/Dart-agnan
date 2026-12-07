import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../dart_api.dart';
import '../calibration_screen.dart';
import '../camera/board_photo.dart';
import '../camera/presentation/board_photo_view.dart';
import '../camera/presentation/camera_screen.dart';
import 'dart_match.dart';

class MatchScreen extends StatefulWidget {
  const MatchScreen({
    super.key,
    required this.api,
    required this.capturePhoto,
    required this.calibration,
    required this.startingScore,
    required this.doubleOut,
  });

  final DartApi api;
  final CaptureBoardPhoto capturePhoto;
  final BoardCalibration calibration;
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
  late BoardCalibration _calibration = widget.calibration;
  late BoardPhoto? _before = _calibration.photo;
  BoardPhoto? _after;
  ThrowAnalysis? _analysis;
  DartThrow? _pending;
  bool _busy = false;
  bool _edited = false;
  bool _clearBoard = false;
  String? _error;
  String? _lastThrow;

  Future<void> _captureBefore() async {
    if (_busy) return;
    setState(() => _busy = true);
    final photo = await widget.capturePhoto(
      context,
      title: 'Zdjęcie przed rzutem',
      instruction: _clearBoard
          ? 'Wyjmij lotki poprzedniego gracza i zachowaj ustawienie kamery.'
          : 'Zrób zdjęcie tarczy w aktualnym stanie przed kolejnym rzutem.',
    );
    if (!mounted) return;
    setState(() {
      _busy = false;
      if (photo == null) return;
      if (photo.size != _calibration.photo.size) {
        _error = 'Rozdzielczość różni się od kalibracji. Ponów zdjęcie lub kalibrację.';
        return;
      }
      _before = photo;
      _clearBoard = false;
      _error = null;
    });
  }

  Future<void> _captureAfter() async {
    if (_before == null || _busy) return;
    setState(() => _busy = true);
    final photo = await widget.capturePhoto(
      context,
      title: 'Zdjęcie po rzucie',
      instruction: 'Zostaw lotki na tarczy i zrób zdjęcie z tej samej pozycji.',
    );
    if (!mounted) return;
    setState(() {
      _busy = false;
      if (photo != null) _after = photo;
    });
    if (photo != null) await _analyze();
  }

  Future<void> _analyze() async {
    final before = _before;
    final after = _after;
    if (before == null || after == null || _busy) return;
    setState(() {
      _busy = true;
      _analysis = null;
      _pending = null;
      _edited = false;
      _error = null;
    });
    try {
      final result = await widget.api.score(
        calibration: _calibration,
        before: before,
        after: after,
      );
      if (!mounted) return;
      setState(() {
        _analysis = result;
        if (result.score case final int score) {
          if (DartThrow.isValidScore(score) &&
              (!result.isDouble || DartThrow.canBeDouble(score))) {
            _pending = DartThrow(score, isDouble: result.isDouble);
          } else {
            _error = 'Serwer zwrócił nieprawidłowy wynik lotki. Wpisz punkty ręcznie.';
          }
        }
      });
    } on DartApiException catch (error) {
      if (mounted) setState(() => _error = error.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _editScore() async {
    if (_busy) return;
    final dart = await showDialog<DartThrow>(
      context: context,
      builder: (context) => _ManualScoreDialog(initial: _pending),
    );
    if (dart == null || !mounted) return;
    setState(() {
      _pending = dart;
      _edited = true;
    });
  }

  void _discardReview() {
    setState(() {
      _after = null;
      _analysis = null;
      _pending = null;
      _edited = false;
      _error = null;
    });
  }

  void _acceptThrow() {
    final dart = _pending;
    if (_busy || dart == null) return;
    setState(() {
      final outcome = _match.record(dart);
      _lastThrow = switch (outcome) {
        TurnOutcome.continuing ||
        TurnOutcome.won => 'Ostatni rzut: ${dart.points} pkt',
        TurnOutcome.nextPlayer =>
          'Ostatni rzut: ${dart.points} pkt. Zmiana gracza.',
        TurnOutcome.bust => 'Bust. Przywrócono wynik z początku kolejki.',
      };
      _clearBoard =
          outcome == TurnOutcome.bust || outcome == TurnOutcome.nextPlayer;
      _before = _clearBoard ? null : _after;
      _after = null;
      _pending = null;
      _analysis = null;
      _edited = false;
      _error = null;
    });
  }

  Future<void> _recalibrate() async {
    if (_busy || _after != null || _pending != null) return;
    setState(() => _busy = true);
    final calibration = await Navigator.push<BoardCalibration>(
      context,
      MaterialPageRoute(
        builder: (_) => CalibrationScreen(
          api: widget.api,
          capturePhoto: widget.capturePhoto,
        ),
      ),
    );
    if (!mounted) return;
    setState(() {
      _busy = false;
      if (calibration != null) {
        _calibration = calibration;
        _before = calibration.photo;
        _clearBoard = false;
        _error = null;
      }
    });
  }

  String _statusText(ThrowAnalysis analysis) => switch (analysis.status) {
    'noNewDart' =>
      'Nie wykryto nowej lotki. Ponów zdjęcie lub wpisz wynik ręcznie.',
    'uncertain' => switch (analysis.reason) {
      'insufficientOverlap' =>
        'Zdjęcia za mało się pokrywają. Ustaw telefon jak przed rzutem.',
      'largeImageChange' =>
        'Kadr lub oświetlenie mocno się zmieniły. Ponów zdjęcie.',
      'multipleCandidateTips' => 'Wykryto kilka możliwych grotów. Wpisz wynik ręcznie lub ponów zdjęcie.',
      _ =>
        'Położenie grotu jest niepewne. Ponów zdjęcie lub wpisz wynik ręcznie.',
    },
    _ =>
      'Wykryte pole ${analysis.field ?? '—'}'
          '${analysis.sector != null ? ', sektor ${analysis.sector}' : ''}'
          '${analysis.multiplier != null ? ', mnożnik ×${analysis.multiplier}' : ''}',
  };

  @override
  Widget build(BuildContext context) {
    final winner = _match.winner;
    final reviewing = _after != null || _pending != null;
    return Scaffold(
      appBar: AppBar(
        title: Text(
          winner == null ? 'Rozgrywka ${widget.startingScore}' : 'Koniec meczu',
        ),
        actions: [
          if (winner == null)
            IconButton(
              onPressed: _busy || reviewing ? null : _recalibrate,
              tooltip: 'Kalibruj ponownie',
              icon: const Icon(Icons.center_focus_strong),
            ),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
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
                              style: Theme.of(context).textTheme.headlineSmall,
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 12),
            if (winner == null)
              Text(
                'Gracz ${_match.player + 1} · Lotka ${_match.dartsThrown + 1}/3',
              ),
            if (_lastThrow case final String message) Text(message),
            const SizedBox(height: 12),
            if (winner != null) ...[
              Text(
                'Wygrywa gracz ${winner + 1}',
                style: Theme.of(context).textTheme.headlineMedium,
              ),
              const SizedBox(height: 12),
              FilledButton(
                onPressed: () =>
                    Navigator.popUntil(context, (route) => route.isFirst),
                child: const Text('Wróć do menu'),
              ),
            ] else ...[
              if (_busy) const LinearProgressIndicator(),
              if (_error case final String error)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 8),
                  child: Text(
                    error,
                    style: TextStyle(
                      color: Theme.of(context).colorScheme.error,
                    ),
                  ),
                ),
              if (reviewing) ..._review(context) else ..._nextThrow(),
            ],
          ],
        ),
      ),
    );
  }

  List<Widget> _nextThrow() => [
    if (_before == null) ...[
      Text(
        _clearBoard
            ? 'Wyjmij lotki poprzedniego gracza i zrób zdjęcie bazowe.'
            : 'Zrób zdjęcie przed kolejnym rzutem.',
      ),
      FilledButton(
        onPressed: _busy ? null : _captureBefore,
        child: const Text('Zrób zdjęcie przed rzutem'),
      ),
    ] else ...[
      const Text(
        'Wykonaj jeden rzut, a następnie zrób zdjęcie. Zostaw wcześniejsze lotki na tarczy.',
      ),
      FilledButton(
        onPressed: _busy ? null : _captureAfter,
        child: const Text('Zrób zdjęcie po rzucie'),
      ),
      TextButton(
        onPressed: _busy ? null : _captureBefore,
        child: const Text('Odśwież zdjęcie bazowe'),
      ),
    ],
    TextButton(
      onPressed: _busy ? null : _editScore,
      child: const Text('Wpisz wynik ręcznie'),
    ),
  ];

  List<Widget> _review(BuildContext context) => [
    if (_after case final BoardPhoto photo)
      SizedBox(
        height: 190,
        child: BoardPhotoView(
          photo: photo,
          markers: [
            if (_analysis?.imageHit case final Offset hit)
              (point: hit, label: '×'),
          ],
        ),
      ),
    if (_busy) const Text('Trwa analiza zdjęć…'),
    if (_analysis case final ThrowAnalysis analysis)
      Text(_statusText(analysis)),
    if (_analysis?.tipSource == 'geometry')
      const Text('Grot oszacowano z kształtu lotki. Sprawdź zaznaczony punkt.'),
    if (_pending case final DartThrow dart)
      Text(
        '${_edited ? 'Wynik ręczny' : 'Wynik z analizy'}: ${dart.points} pkt',
        style: Theme.of(context).textTheme.titleLarge,
      ),
    const SizedBox(height: 8),
    FilledButton(
      onPressed: _busy || _pending == null ? null : _acceptThrow,
      child: const Text('Zatwierdź rzut'),
    ),
    OutlinedButton(
      onPressed: _busy ? null : _editScore,
      child: const Text('Wpisz wynik ręcznie'),
    ),
    if (_after != null)
      Wrap(
        spacing: 8,
        children: [
          TextButton(
            onPressed: _busy ? null : _captureAfter,
            child: const Text('Ponów zdjęcie po rzucie'),
          ),
          if (_error != null)
            TextButton(
              onPressed: _busy ? null : _analyze,
              child: const Text('Ponów analizę'),
            ),
        ],
      ),
    TextButton(
      onPressed: _busy ? null : _discardReview,
      child: const Text('Odrzuć podgląd'),
    ),
  ];
}

class _ManualScoreDialog extends StatefulWidget {
  const _ManualScoreDialog({required this.initial});

  final DartThrow? initial;

  @override
  State<_ManualScoreDialog> createState() => _ManualScoreDialogState();
}

class _ManualScoreDialogState extends State<_ManualScoreDialog> {
  final _form = GlobalKey<FormState>();
  late final _points = TextEditingController(
    text: widget.initial?.points.toString(),
  );
  late bool _double = widget.initial?.isDouble ?? false;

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
