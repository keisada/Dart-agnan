class FrameGeometry {
  const FrameGeometry(this.rawWidth, this.rawHeight, this.rotation);

  final int rawWidth;
  final int rawHeight;
  final int rotation;

  bool get sideways => rotation == 90 || rotation == 270;
  int get width => sideways ? rawHeight : rawWidth;
  int get height => sideways ? rawWidth : rawHeight;

  (int, int) sourcePixel(int x, int y) => switch (rotation) {
    90 => (y, rawHeight - 1 - x),
    180 => (rawWidth - 1 - x, rawHeight - 1 - y),
    270 => (rawWidth - 1 - y, x),
    _ => (x, y),
  };
}
