import 'package:flutter/material.dart';

import '../dart_api.dart';
import 'camera/board_frame.dart';
import 'camera/board_photo.dart';
import 'camera/frame_geometry.dart';
import 'camera/presentation/board_photo_view.dart';
import 'camera/presentation/live_board_camera.dart';

class LiveCalibration {
  const LiveCalibration(this.reference, this.emptyBoard);

  final BoardCalibration reference;
  final BoardFrame emptyBoard;
}

class CalibrationScreen extends StatefulWidget {
  const CalibrationScreen({
    super.key,
    required this.api,
    required this.cameraBuilder,
  });

  final DartApi api;
  final BoardCameraBuilder cameraBuilder;

  @override
  State<CalibrationScreen> createState() => _CalibrationScreenState();
}

class _CalibrationScreenState extends State<CalibrationScreen> {
  static const _labels = ['D20', 'D6', 'D3', 'D11'];

  BoardFrame? _latest;
  BoardFrame? _reference;
  BoardPhoto? _photo;
  final List<Offset> _points = [];
  int? _active = 0;
  bool _busy = false;
  String? _error;

  void _onFrame(BoardFrame frame) {
    if (_latest == null ||
        cameraGeometryDifferences(
          _latest?.cameraFrame,
          frame.cameraFrame,
        ).isNotEmpty) {
      setState(() => _latest = frame);
    } else {
      _latest = frame;
    }
  }

  Future<void> _capture() async {
    final frame = _latest;
    if (frame == null || _busy) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final photo = await frame.photo();
      if (!mounted) return;
      setState(() {
        _photo = photo;
        _reference = frame;
        _points.clear();
        _active = 0;
      });
    } on FormatException catch (error) {
      if (mounted) setState(() => _error = error.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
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
    final reference = _reference;
    if (_busy ||
        photo == null ||
        reference == null ||
        cameraGeometryDifferences(
          reference.cameraFrame,
          _latest?.cameraFrame,
        ).isNotEmpty ||
        _points.length != _labels.length) {
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final calibration = await widget.api.calibrate(photo, List.of(_points));
      if (!mounted) return;
      await reference.onCalibrated?.call();
      if (mounted) {
        Navigator.pop(context, LiveCalibration(calibration, reference));
      }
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
    final changedSession = cameraGeometryDifferences(
      _reference?.cameraFrame,
      _latest?.cameraFrame,
    ).isNotEmpty;
    final instruction = photo == null
        ? 'Ustaw nieruchomo telefon i umieść pustą tarczę w kadrze.'
        : active == null
        ? 'Wybierz oznaczenie, aby poprawić punkt.'
        : 'Wskaż ${_labels[active]} na zewnętrznej krawędzi pierścienia double.';
    return Scaffold(
      appBar: AppBar(title: const Text('Kalibracja tarczy')),
      body: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.all(12),
              child: Text(instruction, textAlign: TextAlign.center),
            ),
            Expanded(
              child: Stack(
                fit: StackFit.expand,
                children: [
                  Center(child: widget.cameraBuilder(_onFrame)),
                  if (photo != null)
                    BoardPhotoView(
                      photo: photo,
                      onPhotoTap: _place,
                      markers: [
                        for (var i = 0; i < _points.length; i++)
                          (point: _points[i], label: _labels[i]),
                      ],
                    ),
                ],
              ),
            ),
            if (photo != null)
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
            if (changedSession || _error != null)
              Padding(
                padding: const EdgeInsets.all(8),
                child: Text(
                  changedSession
                      ? 'Sesja kamery się zmieniła. Ponów zdjęcie.'
                      : _error!,
                  style: TextStyle(color: Theme.of(context).colorScheme.error),
                ),
              ),
            if (_busy) const LinearProgressIndicator(),
            Padding(
              padding: const EdgeInsets.all(12),
              child: photo == null
                  ? FilledButton(
                      onPressed: _busy || _latest == null ? null : _capture,
                      child: const Text('Zrób zdjęcie do kalibracji'),
                    )
                  : Wrap(
                      spacing: 12,
                      alignment: WrapAlignment.center,
                      children: [
                        OutlinedButton(
                          onPressed: _busy
                              ? null
                              : () => setState(() {
                                  _photo = null;
                                  _reference = null;
                                  _error = null;
                                }),
                          child: const Text('Ponów zdjęcie'),
                        ),
                        FilledButton(
                          onPressed:
                              !_busy &&
                                  !changedSession &&
                                  _points.length == _labels.length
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
