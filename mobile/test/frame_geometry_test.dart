import 'package:dart_agnan/features/camera/frame_geometry.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('portrait frames preserve dimensions, all corners and handedness', () {
    const clockwise = FrameGeometry(1280, 720, 90);
    const counterclockwise = FrameGeometry(1280, 720, 270);

    expect((clockwise.width, clockwise.height), (720, 1280));
    expect(clockwise.sourcePixel(0, 0), (0, 719));
    expect(clockwise.sourcePixel(719, 1279), (1279, 0));
    expect(clockwise.sourcePixel(0, 1279), (1279, 719));
    expect(counterclockwise.sourcePixel(0, 0), (1279, 0));
    expect(counterclockwise.sourcePixel(719, 1279), (0, 719));
  });

  test('landscape captures preserve the full raster at 0 and 180 degrees', () {
    const upright = FrameGeometry(640, 480, 0);
    const inverted = FrameGeometry(640, 480, 180);
    expect((upright.width, upright.height), (640, 480));
    expect(upright.sourcePixel(7, 9), (7, 9));
    expect(inverted.sourcePixel(7, 9), (632, 470));
  });
}
