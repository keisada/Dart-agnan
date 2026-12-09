import 'package:flutter/foundation.dart';

abstract final class DetectionConfig {
  static const samplingIntervalMs = 125;
  static const previewLongEdge = 480;
  static const stableSamples = 3;
  static const stableDrift = 0.006;
  static const luminanceDelta = 16;
  static const newChange = 0.0015;
  static const largeChange = 0.15;
  static const periodicInterval = Duration(seconds: 3);
  static const pngEncodingTimeout = Duration(seconds: 8);
  static const maxUncertainScans = 3;
  static const minAutomaticConfidence = 0.60;
  static const diagnostics = bool.fromEnvironment(
    'DART_VISION_LOGS',
    defaultValue: kDebugMode,
  );

  static void log(String step, String message) {
    if (diagnostics) debugPrint('[DartVision][$step] $message');
  }

  static String percent(double fraction) =>
      '${(fraction * 100).toStringAsFixed(2)}%';
}
