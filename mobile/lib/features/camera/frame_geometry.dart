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

List<String> cameraGeometryDifferences(String? expected, String? received) {
  final first = _cameraGeometry(expected);
  final second = _cameraGeometry(received);
  return [
    for (final entry in first.entries)
      if (second.containsKey(entry.key) && second[entry.key] != entry.value)
        '${entry.key}: oczekiwano ${entry.value}, otrzymano ${second[entry.key]}',
  ];
}

Map<String, Object> _cameraGeometry(String? source) {
  final geometry = <String, Object>{};
  for (final token in (source ?? '').split(';')) {
    final separator = token.indexOf('=');
    if (separator <= 0) continue;
    final key = token.substring(0, separator).trim();
    final value = token.substring(separator + 1).trim();
    if (value.isEmpty) continue;
    final normalized = switch (key) {
      'lens' => value,
      'raw' || 'crop' => value.toLowerCase().replaceAll(RegExp(r'\s+'), ''),
      'rotation' => switch (int.tryParse(value)) {
        final int degrees => degrees % 360,
        _ => value,
      },
      'zoom' => double.tryParse(value) ?? value,
      _ => null,
    };
    if (normalized != null) geometry[key] = normalized;
  }
  return geometry;
}
