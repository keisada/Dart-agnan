import 'dart:isolate';
import 'dart:typed_data';

import 'package:camera/camera.dart';
// The camera plugin uses these types to deliver frames to its public API.
// ignore: depend_on_referenced_packages
import 'package:camera_platform_interface/camera_platform_interface.dart';
import 'package:dart_agnan/features/camera/captured_pixels.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test(
    'YUV420 uses padded rows and independent chroma pixel strides',
    () async {
      final y = Uint8List.fromList([
        81,
        81,
        41,
        41,
        0,
        81,
        81,
        41,
        41,
        0,
        16,
        16,
        235,
        235,
        0,
        16,
        16,
        235,
        235,
      ]);
      final u = Uint8List.fromList([90, 0, 240, 0, 0, 128, 0, 128]);
      final v = Uint8List.fromList([240, 0, 110, 0, 0, 128, 0, 128]);
      final image = CameraImage.fromPlatformInterface(
        CameraImageData(
          format: const CameraImageFormat(ImageFormatGroup.yuv420, raw: 35),
          width: 4,
          height: 4,
          planes: [
            CameraImagePlane(bytes: y, bytesPerRow: 5, bytesPerPixel: 1),
            CameraImagePlane(bytes: u, bytesPerRow: 5, bytesPerPixel: 2),
            CameraImagePlane(bytes: v, bytesPerRow: 5, bytesPerPixel: 2),
          ],
        ),
      );
      final captured = CapturedPixels.copy(image, 90);
      for (final plane in [y, u, v]) {
        plane.fillRange(0, plane.length, 0);
      }

      expect(captured.luminanceAt(3, 3), 235);
      final rgba = await Isolate.run(() => captured.toRgba(4, 4));
      List<int> at(int x, int y) =>
          rgba.sublist((y * 4 + x) * 4, (y * 4 + x) * 4 + 4);
      expect(at(0, 0), [0, 0, 0, 255]);
      expect(at(3, 0), [255, 0, 0, 255]);
      expect(at(0, 3), [255, 255, 255, 255]);
      expect(at(3, 3), [0, 0, 255, 255]);
    },
  );

  test(
    'BGRA uses four bytes per pixel when the platform omits pixel stride',
    () {
      final image = CameraImage.fromPlatformInterface(
        CameraImageData(
          format: const CameraImageFormat(ImageFormatGroup.bgra8888, raw: 0),
          width: 1,
          height: 2,
          planes: [
            CameraImagePlane(
              bytes: Uint8List.fromList([10, 20, 30, 255, 0, 40, 50, 60, 255]),
              bytesPerRow: 5,
            ),
          ],
        ),
      );
      final captured = CapturedPixels.copy(image, 270);

      expect((captured.geometry.width, captured.geometry.height), (2, 1));
      expect(captured.toRgba(2, 1), [30, 20, 10, 255, 60, 50, 40, 255]);
    },
  );
}
