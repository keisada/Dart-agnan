import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../board_frame.dart';
import '../board_photo.dart';
import '../detection_config.dart';
import '../frame_geometry.dart';

typedef BoardCameraBuilder = Widget Function(ValueChanged<BoardFrame> onFrame);

class BoardCameraSession extends ChangeNotifier with WidgetsBindingObserver {
  BoardCameraSession() {
    WidgetsBinding.instance.addObserver(this);
  }

  static const _screen = MethodChannel('dart_agnan/screen');
  final _listeners = <ValueChanged<BoardFrame>>{};
  final _clock = Stopwatch()..start();
  CameraDescription? _camera;
  CameraController? _controller;
  Future<void>? _closing;
  Timer? _idle;
  BoardFrameStability _stability = BoardFrameStability();
  ui.Image? _preview;
  String? _error;
  bool _opening = false;
  bool _rendering = false;
  bool _foreground = true;
  bool _disposed = false;
  int _generation = 0;
  int _sampleNumber = 0;
  int _throttledSamples = 0;

  Widget buildPreview(ValueChanged<BoardFrame> onFrame) =>
      LiveBoardCamera(session: this, onFrame: onFrame);

  void _subscribe(ValueChanged<BoardFrame> listener) {
    _idle?.cancel();
    _listeners.add(listener);
    DetectionConfig.log(
      'camera',
      'Podłączono odbiorcę, razem ${_listeners.length}.',
    );
    unawaited(_open());
  }

  void _unsubscribe(ValueChanged<BoardFrame> listener) {
    _listeners.remove(listener);
    DetectionConfig.log(
      'camera',
      'Odłączono odbiorcę, razem ${_listeners.length}.',
    );
    if (_listeners.isEmpty && !_disposed) {
      // Navigation between calibration and match briefly replaces the preview widget.
      _idle = Timer(const Duration(milliseconds: 600), _release);
    }
  }

  bool get _required => !_disposed && _foreground && _listeners.isNotEmpty;

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    _foreground = state == AppLifecycleState.resumed;
    if (_foreground) {
      unawaited(_open());
    } else {
      _release();
    }
  }

  Future<void> _open() async {
    if (!_required || _opening || _controller != null) return;
    _opening = true;
    final generation = _generation;
    _error = null;
    CameraController? candidate;
    try {
      await _closing;
      if (!_required || generation != _generation) return;
      final cameras = await availableCameras();
      if (!_required || generation != _generation) return;
      final rear = cameras.where(
        (camera) => camera.lensDirection == CameraLensDirection.back,
      );
      if (rear.isEmpty) throw StateError('Brak tylnej kamery.');
      final camera = rear.firstWhere(
        (camera) => camera.name == _camera?.name,
        orElse: () => rear.first,
      );
      final isAndroid = defaultTargetPlatform == TargetPlatform.android;
      candidate = CameraController(
        camera,
        ResolutionPreset.high,
        enableAudio: false,
        imageFormatGroup: isAndroid
            ? ImageFormatGroup.yuv420
            : ImageFormatGroup.bgra8888,
      );
      await candidate.initialize();
      await candidate.lockCaptureOrientation(DeviceOrientation.portraitUp);
      final minZoom = await candidate.getMinZoomLevel();
      final maxZoom = await candidate.getMaxZoomLevel();
      final zoom = 1.0.clamp(minZoom, maxZoom);
      await candidate.setZoomLevel(zoom);
      if (!_required || generation != _generation) return;

      _stability = BoardFrameStability();
      final rotation = isAndroid ? camera.sensorOrientation : 0;
      await candidate.startImageStream(
        (image) => _sample(image, camera.name, rotation, zoom, generation),
      );
      if (!_required || generation != _generation) return;
      _camera = camera;
      _controller = candidate;
      DetectionConfig.log(
        'camera',
        'Strumień dostępny, generation=$generation.',
      );
      unawaited(_keepScreenOn(true));
    } catch (error, stack) {
      DetectionConfig.log(
        'camera',
        'Błąd uruchamiania strumienia: $error\n$stack',
      );
      if (_required) _error = 'Nie udało się uruchomić kamery: $error';
    } finally {
      if (!identical(_controller, candidate)) await candidate?.dispose();
      _opening = false;
      if (!_disposed) notifyListeners();
      if (_required &&
          _controller == null &&
          _error == null &&
          generation != _generation) {
        unawaited(_open());
      }
    }
  }

  void _sample(
    CameraImage image,
    String lens,
    int rotation,
    double zoom,
    int generation,
  ) {
    if (!_required || generation != _generation || _controller == null) {
      DetectionConfig.log(
        'sample',
        'Pominięto callback: required=$_required, generation=$generation/$_generation, controller=${_controller != null}.',
      );
      return;
    }
    if (_clock.elapsedMilliseconds < DetectionConfig.samplingIntervalMs) {
      _throttledSamples++;
      return;
    }
    _clock.reset();
    final geometry = FrameGeometry(image.width, image.height, rotation);
    final source =
        'lens=$lens;raw=${image.width}x${image.height};rotation=$rotation;'
        'format=${image.format.group.name};crop=full;zoom=$zoom';
    final number = ++_sampleNumber;
    final skipped = _throttledSamples;
    _throttledSamples = 0;
    try {
      final signature = _signature(image);
      final stable = _stability.sample(signature);
      final frame = BoardFrame(
        signature,
        () => _encode(image, geometry, source),
        isStable: stable,
        cameraFrame: source,
        sampleNumber: number,
        stableSampleCount: _stability.matchingSamples,
      );
      final drift = _stability.lastDrift;
      DetectionConfig.log(
        'sample',
        'Klatka $number ${geometry.width}×${geometry.height}, stable=$stable, '
            'seria=${_stability.matchingSamples}, drift=${drift == null ? 'pierwsza' : DetectionConfig.percent(drift)}, '
            'odbiorcy=${_listeners.length}, pominięte przez limit próbkowania=$skipped.',
      );
      for (final listener in List.of(_listeners)) {
        try {
          listener(frame);
        } catch (error, stack) {
          DetectionConfig.log(
            'sample',
            'Błąd odbiorcy klatki $number: $error\n$stack',
          );
        }
      }
    } catch (error, stack) {
      DetectionConfig.log(
        'sample',
        'Błąd odczytu klatki $number ($source): $error\n$stack',
      );
    }
    if (!_rendering) unawaited(_render(image, geometry, generation));
  }

  Future<void> _render(
    CameraImage image,
    FrameGeometry geometry,
    int generation,
  ) async {
    _rendering = true;
    try {
      final scale = math.min(
        1.0,
        DetectionConfig.previewLongEdge /
            math.max(geometry.width, geometry.height),
      );
      final preview = await _decodeRgb(
        image,
        geometry,
        (geometry.width * scale).round(),
        (geometry.height * scale).round(),
      );
      if (_disposed || generation != _generation) {
        preview.dispose();
        return;
      }
      final previous = _preview;
      _preview = preview;
      if (previous != null) {
        WidgetsBinding.instance.addPostFrameCallback((_) => previous.dispose());
      }
      notifyListeners();
    } catch (error, stack) {
      DetectionConfig.log(
        'preview',
        'Błąd przetwarzania podglądu: $error\n$stack',
      );
      if (!_disposed && generation == _generation) {
        _error = error is FormatException
            ? error.message
            : 'Błąd przetwarzania klatki kamery.';
        notifyListeners();
      }
    } finally {
      _rendering = false;
    }
  }

  void _release() {
    _generation++;
    final controller = _controller;
    _controller = null;
    if (controller != null) {
      _closing = controller.dispose();
      unawaited(_closing);
      unawaited(_keepScreenOn(false));
    }
    final previous = _preview;
    _preview = null;
    if (previous != null) {
      WidgetsBinding.instance.addPostFrameCallback((_) => previous.dispose());
    }
    if (!_disposed) notifyListeners();
  }

  Future<void> _keepScreenOn(bool enabled) async {
    if (defaultTargetPlatform == TargetPlatform.android) {
      await _screen.invokeMethod<void>('keepScreenOn', enabled);
    }
  }

  @override
  void dispose() {
    _disposed = true;
    _idle?.cancel();
    WidgetsBinding.instance.removeObserver(this);
    _release();
    super.dispose();
  }
}

class LiveBoardCamera extends StatefulWidget {
  const LiveBoardCamera({
    super.key,
    required this.session,
    required this.onFrame,
  });

  final BoardCameraSession session;
  final ValueChanged<BoardFrame> onFrame;

  @override
  State<LiveBoardCamera> createState() => _LiveBoardCameraState();
}

class _LiveBoardCameraState extends State<LiveBoardCamera> {
  void _frame(BoardFrame frame) {
    if (mounted) widget.onFrame(frame);
  }

  @override
  void initState() {
    super.initState();
    widget.session._subscribe(_frame);
  }

  @override
  void didUpdateWidget(LiveBoardCamera oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.session != widget.session) {
      oldWidget.session._unsubscribe(_frame);
      widget.session._subscribe(_frame);
    }
  }

  @override
  void dispose() {
    widget.session._unsubscribe(_frame);
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: widget.session,
    builder: (context, _) {
      final session = widget.session;
      if (session._error case final String error) {
        return Material(
          child: Center(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(error, textAlign: TextAlign.center),
                TextButton(
                  onPressed: () {
                    session._release();
                    unawaited(session._open());
                  },
                  child: const Text('Ponów uruchomienie'),
                ),
              ],
            ),
          ),
        );
      }
      if (session._preview case final ui.Image image) {
        return RawImage(image: image, fit: BoxFit.contain);
      }
      return const Center(child: CircularProgressIndicator());
    },
  );
}

BoardSignature _signature(CameraImage image) {
  const columns = 128;
  const rows = 96;
  final values = Uint8List(columns * rows);
  final plane = image.planes.first;
  final bgra = image.format.group == ImageFormatGroup.bgra8888;
  final pixelStride = plane.bytesPerPixel ?? (bgra ? 4 : 1);
  for (var y = 0; y < rows; y++) {
    final row = (y * image.height ~/ rows) * plane.bytesPerRow;
    for (var x = 0; x < columns; x++) {
      final pixel = row + (x * image.width ~/ columns) * pixelStride;
      values[y * columns + x] = bgra
          ? (29 * plane.bytes[pixel] +
                    150 * plane.bytes[pixel + 1] +
                    77 * plane.bytes[pixel + 2]) >>
                8
          : plane.bytes[pixel];
    }
  }
  return BoardSignature(values);
}

Future<BoardPhoto> _encode(
  CameraImage raw,
  FrameGeometry geometry,
  String source,
) async {
  final image = await _decodeRgb(
    raw,
    geometry,
    geometry.width,
    geometry.height,
  );
  try {
    final png = await image.toByteData(format: ui.ImageByteFormat.png);
    if (png == null) {
      throw const FormatException('Nie udało się zapisać klatki.');
    }
    return BoardPhoto(
      bytes: png.buffer.asUint8List(png.offsetInBytes, png.lengthInBytes),
      width: geometry.width,
      height: geometry.height,
      subtype: 'png',
      cameraFrame: source,
    );
  } finally {
    image.dispose();
  }
}

Future<ui.Image> _decodeRgb(
  CameraImage raw,
  FrameGeometry geometry,
  int width,
  int height,
) async {
  if (raw.format.group != ImageFormatGroup.bgra8888 && raw.planes.length != 3) {
    throw const FormatException('Nieobsługiwany format obrazu z kamery.');
  }
  final rgba = await compute(_toRgba, (raw, geometry, width, height));
  final decoded = Completer<ui.Image>();
  ui.decodeImageFromPixels(
    rgba,
    width,
    height,
    ui.PixelFormat.rgba8888,
    decoded.complete,
  );
  return decoded.future;
}

int _planeAt(Plane plane, int x, int y) =>
    plane.bytes[y * plane.bytesPerRow + x * (plane.bytesPerPixel ?? 1)];

Uint8List _toRgba((CameraImage, FrameGeometry, int, int) input) {
  final (raw, geometry, width, height) = input;
  final rgba = Uint8List(width * height * 4);
  final bgra = raw.format.group == ImageFormatGroup.bgra8888;
  final plane = raw.planes.first;
  for (var y = 0; y < height; y++) {
    final row = y * geometry.height ~/ height;
    for (var x = 0; x < width; x++) {
      final col = x * geometry.width ~/ width;
      final (sourceX, sourceY) = geometry.sourcePixel(col, row);
      final output = (y * width + x) * 4;
      if (bgra) {
        final pixel = sourceY * plane.bytesPerRow + sourceX * 4;
        rgba[output] = plane.bytes[pixel + 2];
        rgba[output + 1] = plane.bytes[pixel + 1];
        rgba[output + 2] = plane.bytes[pixel];
      } else {
        final luma =
            298 * (_planeAt(plane, sourceX, sourceY) - 16).clamp(0, 255);
        final u = _planeAt(raw.planes[1], sourceX ~/ 2, sourceY ~/ 2) - 128;
        final v = _planeAt(raw.planes[2], sourceX ~/ 2, sourceY ~/ 2) - 128;
        rgba[output] = ((luma + 409 * v + 128) >> 8).clamp(0, 255);
        rgba[output + 1] = ((luma - 100 * u - 208 * v + 128) >> 8).clamp(
          0,
          255,
        );
        rgba[output + 2] = ((luma + 516 * u + 128) >> 8).clamp(0, 255);
      }
      rgba[output + 3] = 255;
    }
  }
  return rgba;
}
