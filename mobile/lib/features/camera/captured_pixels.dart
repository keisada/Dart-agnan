import 'dart:typed_data';

import 'package:camera/camera.dart';

import 'frame_geometry.dart';

/// A snapshot that outlives the camera callback and its plane buffers.
class CapturedPixels {
  CapturedPixels.copy(CameraImage image, int rotation)
    : geometry = FrameGeometry(image.width, image.height, rotation),
      _isBgra = image.format.group == ImageFormatGroup.bgra8888,
      _planes = List.unmodifiable([
        for (final plane in image.planes)
          _CapturedPlane.copy(
            plane,
            defaultPixelStride: image.format.group == ImageFormatGroup.bgra8888
                ? 4
                : 1,
          ),
      ]) {
    if (_isBgra && _planes.length == 1) {
      _planes.single.validate(image.width, image.height, 4);
    } else if (image.format.group == ImageFormatGroup.yuv420 &&
        _planes.length == 3) {
      _planes[0].validate(image.width, image.height, 1);
      for (final plane in _planes.skip(1)) {
        plane.validate((image.width + 1) ~/ 2, (image.height + 1) ~/ 2, 1);
      }
    } else {
      throw const FormatException('Nieobsługiwany format obrazu z kamery.');
    }
  }

  final FrameGeometry geometry;
  final bool _isBgra;
  final List<_CapturedPlane> _planes;

  int luminanceAt(int x, int y) {
    final plane = _planes.first;
    final pixel = plane.offset(x, y);
    final data = plane.bytes;
    return _isBgra
        ? (29 * data[pixel] + 150 * data[pixel + 1] + 77 * data[pixel + 2]) >> 8
        : data[pixel];
  }

  Uint8List toRgba(int width, int height) {
    final rgba = Uint8List(width * height * 4);
    final plane = _planes.first;
    for (var y = 0; y < height; y++) {
      final row = y * geometry.height ~/ height;
      for (var x = 0; x < width; x++) {
        final col = x * geometry.width ~/ width;
        final (sourceX, sourceY) = geometry.sourcePixel(col, row);
        final output = (y * width + x) * 4;
        if (_isBgra) {
          final pixel = plane.offset(sourceX, sourceY);
          rgba[output] = plane.bytes[pixel + 2];
          rgba[output + 1] = plane.bytes[pixel + 1];
          rgba[output + 2] = plane.bytes[pixel];
        } else {
          // BT.601 limited-range YUV, with a shared chroma sample per 2×2 block.
          final luma = 298 * (plane.at(sourceX, sourceY) - 16).clamp(0, 255);
          final u = _planes[1].at(sourceX ~/ 2, sourceY ~/ 2) - 128;
          final v = _planes[2].at(sourceX ~/ 2, sourceY ~/ 2) - 128;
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
}

class _CapturedPlane {
  _CapturedPlane.copy(Plane plane, {required int defaultPixelStride})
    : bytes = Uint8List.fromList(plane.bytes).asUnmodifiableView(),
      rowStride = plane.bytesPerRow,
      pixelStride = plane.bytesPerPixel ?? defaultPixelStride;

  final Uint8List bytes;
  final int rowStride;
  final int pixelStride;

  int offset(int x, int y) => y * rowStride + x * pixelStride;
  int at(int x, int y) => bytes[offset(x, y)];

  void validate(int width, int height, int sampleBytes) {
    final rowBytes = (width - 1) * pixelStride + sampleBytes;
    if (width <= 0 ||
        height <= 0 ||
        pixelStride < sampleBytes ||
        rowStride < rowBytes ||
        bytes.length < offset(width - 1, height - 1) + sampleBytes) {
      throw const FormatException('Nieprawidłowy układ danych klatki kamery.');
    }
  }
}
