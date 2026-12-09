import 'dart:io';
import 'dart:ui' as ui;

import 'package:dart_agnan/dart_api.dart';
import 'package:dart_agnan/features/camera/board_photo.dart';
import 'package:flutter_test/flutter_test.dart';

class _LiveHttpOverrides extends HttpOverrides {}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const url = String.fromEnvironment('LIVE_API_TEST_URL');

  test(
    'Flutter client reaches live calibration, scoring and board clear endpoints',
    () async {
      await HttpOverrides.runWithHttpOverrides(() async {
        final api = DartApi(baseUrl: url);
        addTearDown(api.close);
        final bytes = await File('../Backend/data/dartboard.jpg').readAsBytes();
        final before = await BoardPhoto.decode(bytes);
        expect(before.size, const ui.Size(1080, 1920));
        final calibration = await api.calibrate(before, const [
          ui.Offset(470, 498),
          ui.Offset(861, 910),
          ui.Offset(477, 1320),
          ui.Offset(200, 922),
        ]);
        final unchanged = await api.score(
          calibration: calibration,
          before: before,
          after: before,
        );
        expect(unchanged.status, 'noNewDart');
        expect(unchanged.score, isNull);
        final empty = await api.checkClear(
          calibration: calibration,
          current: before,
        );
        expect(empty.status, BoardClearStatus.empty);

        // Draw a controlled change to exercise the real inference path. This
        // checks integration and does not measure accuracy on real darts.
        final codec = await ui.instantiateImageCodec(bytes);
        final image = (await codec.getNextFrame()).image;
        codec.dispose();
        final recorder = ui.PictureRecorder();
        ui.Canvas(recorder)
          ..drawImage(image, ui.Offset.zero, ui.Paint())
          ..drawLine(
            const ui.Offset(470, 670),
            const ui.Offset(550, 690),
            ui.Paint()
              ..color = const ui.Color(0xffffffff)
              ..strokeWidth = 12,
          );
        final picture = recorder.endRecording();
        final marked = await picture.toImage(before.width, before.height);
        picture.dispose();
        image.dispose();
        final png = (await marked.toByteData(format: ui.ImageByteFormat.png))!;
        marked.dispose();
        final after = await BoardPhoto.decode(png.buffer.asUint8List());
        final changed = await api.score(
          calibration: calibration,
          before: before,
          after: after,
        );
        expect(changed.status, anyOf('detected', 'uncertain'));
        if (changed.status == 'detected') {
          expect(changed.score, isA<int>());
          expect(changed.imageHit, isNotNull);
          expect(changed.confirmedFrames, 1);
        }
        final notCleared = await api.checkClear(
          calibration: calibration,
          current: after,
        );
        expect(
          notCleared.status,
          anyOf(BoardClearStatus.occupied, BoardClearStatus.uncertain),
        );
      }, _LiveHttpOverrides());
    },
    skip: url.isEmpty
        ? 'Pass LIVE_API_TEST_URL to run against FastAPI.'
        : false,
  );
}
