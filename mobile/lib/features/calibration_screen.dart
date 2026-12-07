import 'package:flutter/material.dart';

import '../dart_api.dart';
import 'camera/board_photo.dart';
import 'camera/presentation/board_photo_view.dart';
import 'camera/presentation/camera_screen.dart';

class CalibrationScreen extends StatefulWidget {
  const CalibrationScreen({
    super.key,
    required this.api,
    required this.capturePhoto,
  });

  final DartApi api;
  final CaptureBoardPhoto capturePhoto;

  @override
  State<CalibrationScreen> createState() => _CalibrationScreenState();
}

class _CalibrationScreenState extends State<CalibrationScreen> {
  static const _labels = ['D20', 'D6', 'D3', 'D11'];

  BoardPhoto? _photo;
  final List<Offset> _points = [];
  int? _active = 0;
  bool _busy = false;
  String? _error;

  Future<void> _capture() async {
    if (_busy) return;
    setState(() => _busy = true);
    final photo = await widget.capturePhoto(
      context,
      title: 'Zdjęcie do kalibracji',
      instruction: 'Wyjmij lotki i ustaw całą tarczę w kadrze.',
    );
    if (!mounted) return;
    setState(() {
      _busy = false;
      if (photo != null) {
        _photo = photo;
        _points.clear();
        _active = 0;
        _error = null;
      }
    });
  }

  void _place(Offset point) {
    final index = _active;
    if (index == null || _busy) return;
    setState(() {
      if (index < _points.length) {
        _points[index] = point;
        _active = _points.length < _labels.length ? _points.length : null;
      } else {
        _points.add(point);
        _active = _points.length < _labels.length ? _points.length : null;
      }
      _error = null;
    });
  }

  Future<void> _submit() async {
    final photo = _photo;
    if (_busy || photo == null || _points.length != _labels.length) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final calibration = await widget.api.calibrate(photo, List.of(_points));
      if (mounted) Navigator.pop(context, calibration);
    } on DartApiException catch (error) {
      if (mounted) setState(() => _error = error.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final photo = _photo;
    final active = _active;
    return Scaffold(
      appBar: AppBar(title: const Text('Kalibracja tarczy')),
      body: SafeArea(
        child: photo == null
            ? Center(
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Text(
                        'Zrób zdjęcie pustej tarczy. Podczas gry trzymaj telefon w tej samej pozycji.',
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 16),
                      FilledButton(
                        onPressed: _busy ? null : _capture,
                        child: const Text('Zrób zdjęcie tarczy'),
                      ),
                    ],
                  ),
                ),
              )
            : Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.all(12),
                    child: Text(
                      active == null
                          ? 'Wybierz oznaczenie, aby poprawić punkt.'
                          : 'Wskaż ${_labels[active]} na zewnętrznej krawędzi pierścienia double.',
                    ),
                  ),
                  Expanded(
                    child: BoardPhotoView(
                      photo: photo,
                      onPhotoTap: _place,
                      markers: [
                        for (var i = 0; i < _points.length; i++)
                          (point: _points[i], label: _labels[i]),
                      ],
                    ),
                  ),
                  Wrap(
                    spacing: 8,
                    alignment: WrapAlignment.center,
                    children: [
                      for (var i = 0; i < _labels.length; i++)
                        ChoiceChip(
                          label: Text(_labels[i]),
                          selected: active == i,
                          onSelected: !_busy && i <= _points.length
                              ? (_) => setState(() => _active = i)
                              : null,
                        ),
                    ],
                  ),
                  if (_error case final String error)
                    Padding(
                      padding: const EdgeInsets.all(8),
                      child: Text(
                        error,
                        style: TextStyle(
                          color: Theme.of(context).colorScheme.error,
                        ),
                      ),
                    ),
                  if (_busy) const LinearProgressIndicator(),
                  Padding(
                    padding: const EdgeInsets.all(12),
                    child: Wrap(
                      spacing: 12,
                      alignment: WrapAlignment.center,
                      children: [
                        OutlinedButton(
                          onPressed: _busy ? null : _capture,
                          child: const Text('Ponów zdjęcie'),
                        ),
                        FilledButton(
                          onPressed: !_busy && _points.length == _labels.length
                              ? _submit
                              : null,
                          child: const Text('Zatwierdź kalibrację'),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
      ),
    );
  }
}
