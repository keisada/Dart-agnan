abstract final class DetectionConfig {
  static const samplingIntervalMs = 125;
  static const previewLongEdge = 480;
  static const stableSamples = 3;
  static const stableDrift = 0.006;
  static const luminanceDelta = 16;
  static const newChange = 0.0015;
  static const largeChange = 0.15;
  static const periodicInterval = Duration(seconds: 3);
  static const normalizedRepeatRadius = 22.0;
  static const maxUncertainScans = 3;
  static const minConfirmedFrames = 2;
  static const minAutomaticConfidence = 0.60;
}
