import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:dart_agnan/dart_api.dart';
import 'package:dart_agnan/features/calibration_screen.dart';
import 'package:dart_agnan/features/camera/board_frame.dart';
import 'package:dart_agnan/features/camera/board_photo.dart';
import 'package:dart_agnan/features/camera/presentation/board_photo_view.dart';
import 'package:dart_agnan/features/match/match_screen.dart';
import 'package:dart_agnan/main.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

const _images = [
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEElEQVR4nGP8z4AATEhsBgAZNQEDGy9LEgAAAABJRU5ErkJggg==',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEklEQVR4nGNkaGCAAyYEk4EBAAxOAIQ6VnjJAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAFElEQVR4nGNkYPjPAANMcBYDAwMAFzcBA2gDZRsAAAAASUVORK5CYII=',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEklEQVR4nGP8/58BDpgQTAYGADEdAgLG4pxbAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEklEQVR4nGP8//8/AwwwwVkMDAwASAYDAQpbw8oAAAAASUVORK5CYII=',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEklEQVR4nGP8v5QBDpgQTAYGACitAaiV8ys5AAAAAElFTkSuQmCC',
];

class FakeCamera {
  FakeCamera(this.tester);

  final WidgetTester tester;
  Widget build(ValueChanged<BoardFrame> onFrame) => _FakePreview(onFrame);

  void emit(BoardFrame frame) =>
      tester.widget<_FakePreview>(find.byType(_FakePreview)).onFrame(frame);

  void burst(int image, int darts) {
    for (var index = 0; index < 3; index++) {
      emit(_frame(image, darts));
    }
  }
}

class _FakePreview extends StatelessWidget {
  const _FakePreview(this.onFrame);

  final ValueChanged<BoardFrame> onFrame;

  @override
  Widget build(BuildContext context) =>
      const SizedBox.expand(key: ValueKey('camera-preview'));
}

BoardPhoto _photo(int image, {String? cameraFrame}) => BoardPhoto(
  bytes: base64Decode(_images[image]),
  width: 400,
  height: 200,
  subtype: 'png',
  cameraFrame: cameraFrame,
);

BoardFrame _frame(
  int image,
  int darts, {
  bool isStable = true,
  int? stableSampleCount,
  String? cameraFrame,
  Future<void> Function()? onCalibrated,
}) => BoardFrame(
  BoardSignature(Uint8List(1000)..fillRange(0, darts * 10, 90)),
  () async => _photo(image, cameraFrame: cameraFrame),
  isStable: isStable,
  stableSampleCount: stableSampleCount,
  cameraFrame: cameraFrame,
  onCalibrated: onCalibrated,
);

http.Response _detected(
  int points, {
  Offset? boardHit,
  bool geometry = false,
}) => http.Response(
  jsonEncode({
    'success': true,
    'calibrationId': 'cal',
    'detected': true,
    'detectionStatus': 'detected',
    'field': points == 60 ? 'T20' : 'S$points',
    'sector': points == 60 ? 20 : points,
    'multiplier': points == 60 ? 3 : 1,
    'score': points,
    'hit': {
      'x': boardHit?.dx ?? (points == 60 ? 500 : 500 + points * 4),
      'y': boardHit?.dy ?? (points == 60 ? 245 : 400 + points * 4),
    },
    'imageHit': {'x': 200, 'y': 100},
    'tipSource': geometry ? 'geometry' : 'model',
    'peakStrength': geometry ? null : 0.85,
    'confidence': 0.90,
    'confirmedFrames': 1,
  }),
  200,
);

http.Response _noDart() => http.Response(
  '{"success":true,"calibrationId":"cal","detected":false,'
  '"detectionStatus":"noNewDart","detectionReason":"noImageChange"}',
  200,
);

Future<void> _tap(WidgetTester tester, Finder finder) async {
  await tester.ensureVisible(finder);
  await tester.pump();
  await tester.tap(finder);
  await tester.pumpAndSettle();
}

Future<void> _enterManualScore(WidgetTester tester, String points) async {
  await _tap(tester, find.text('Wpisz wynik ręcznie'));
  await tester.enterText(find.byType(TextFormField), points);
  await _tap(tester, find.text('Użyj wyniku'));
}

void main() {
  testWidgets(
    'live calibration, ordered frames and one score update after three darts',
    (tester) async {
      final camera = FakeCamera(tester);
      final pairs = [(0, 1), (1, 2), (2, 3), (0, 5), (0, 2), (0, 4), (4, 5)];
      final second = Completer<http.Response>();
      final third = Completer<http.Response>();
      var requests = 0;
      var cameraLocks = 0;
      Map<String, dynamic>? calibrationBody;
      final api = DartApi(
        client: MockClient((req) async {
          if (req.url.path == '/api/calibrate') {
            calibrationBody = jsonDecode(req.body) as Map<String, dynamic>;
            return http.Response('{"success":true,"calibrationId":"cal"}', 200);
          }
          final (before, after) = pairs[requests++];
          final body = latin1.decode(req.bodyBytes);
          if (requests >= 4 && requests <= 6) {
            expectSync(req.url.path, '/api/check-clear');
            final parts = body
                .split('name="reference"')[1]
                .split('name="current"');
            expectSync(parts[0], contains(latin1.decode(_photo(0).bytes)));
            expectSync(parts[1], contains(latin1.decode(_photo(after).bytes)));
            return switch (requests) {
              4 => http.Response(
                '{"success":true,"calibrationId":"cal","boardStatus":"occupied","reason":"remainingDart"}',
                200,
              ),
              5 => _noDart(),
              _ => http.Response(
                '{"success":true,"calibrationId":"cal","boardStatus":"empty","reason":"matchesEmptyReference"}',
                200,
              ),
            };
          }
          expectSync(req.url.path, '/api/score');
          expectSync(
            RegExp('name="additionalFrames"').allMatches(body).length,
            0,
          );
          final parts = body.split('name="before"')[1].split('name="after"');
          expectSync(parts[0], contains(latin1.decode(_photo(before).bytes)));
          expectSync(parts[1], contains(latin1.decode(_photo(after).bytes)));
          if (before == 0) {
            expectSync(body, isNot(contains('name="reference"')));
          } else {
            final reference = body.split('name="reference"')[1];
            expectSync(reference, contains(latin1.decode(_photo(0).bytes)));
          }
          return switch (requests) {
            1 => _detected(60),
            2 => second.future,
            3 => third.future,
            _ => _detected(10),
          };
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(MyApp(api: api, cameraBuilder: camera.build));

      await _tap(tester, find.text('Nowa gra'));
      await _tap(tester, find.text('501'));
      await _tap(tester, find.text('Przejdź do kalibracji'));
      camera.emit(_frame(4, 0, isStable: false));
      await tester.pump();
      await _tap(tester, find.text('Zrób zdjęcie do kalibracji'));
      expect(
        tester.widget<BoardPhotoView>(find.byType(BoardPhotoView)).photo.bytes,
        _photo(4).bytes,
      );

      await _tap(tester, find.text('Ponów zdjęcie'));
      camera.emit(
        _frame(
          0,
          0,
          isStable: false,
          onCalibrated: () async {
            expect(calibrationBody, isNotNull);
            cameraLocks++;
          },
        ),
      );
      await tester.pump();
      await _tap(tester, find.text('Zrób zdjęcie do kalibracji'));
      final viewport = tester.getRect(find.byType(BoardPhotoView));
      final bounds = containedPhotoBounds(
        _photo(0).size,
        viewport.size,
      ).shift(viewport.topLeft);
      Future<void> point(double x, double y) async {
        await tester.tapAt(
          bounds.topLeft + Offset(x * bounds.width, y * bounds.height),
        );
        await tester.pumpAndSettle();
      }

      await point(0.5, 0.1);
      await point(0.9, 0.5);
      await point(0.5, 0.9);
      await point(0.1, 0.5);
      await _tap(tester, find.widgetWithText(ChoiceChip, 'D20'));
      await point(0.55, 0.1);
      expect(cameraLocks, 0);
      await _tap(tester, find.text('Zatwierdź kalibrację'));
      expect(cameraLocks, 1);

      expect(calibrationBody!['imageWidth'], 400);
      expect(calibrationBody!['imageHeight'], 200);
      final sent = calibrationBody!['points'] as List;
      expect(sent[0]['x'], closeTo(220, 0.01));
      expect(sent[0]['y'], closeTo(20, 0.01));
      expect(sent[1]['x'], closeTo(360, 0.01));
      expect(sent[2]['y'], closeTo(180, 0.01));
      expect(sent[3]['x'], closeTo(40, 0.01));
      expect(find.byKey(const ValueKey('camera-preview')), findsOneWidget);

      camera.emit(_frame(1, 1, isStable: false, stableSampleCount: 1));
      camera.emit(_frame(1, 1, isStable: false, stableSampleCount: 2));
      await tester.pumpAndSettle();
      expect(requests, 0);

      camera.emit(_frame(1, 1, stableSampleCount: 3));
      await tester.pumpAndSettle();
      expect(find.text('Gracz 1 · Lotka 2/3'), findsOneWidget);
      expect(find.text('501 pkt'), findsNWidgets(2));

      camera.burst(2, 2);
      await tester.pump();
      camera.burst(3, 3);
      await tester.pump();
      expect(requests, 2);
      second.complete(_detected(20));
      await tester.pump();
      expect(requests, 2);
      expect(find.text('Gracz 1 · Lotka 3/3'), findsOneWidget);
      expect(find.text('501 pkt'), findsNWidgets(2));

      camera.emit(_frame(3, 3));
      await tester.pump();
      expect(requests, 3);
      third.complete(_detected(10));
      await tester.pumpAndSettle();
      expect(find.text('411 pkt'), findsOneWidget);
      expect(find.text('Gracz 2 · Lotka 1/3'), findsOneWidget);
      expect(find.textContaining('Wyjmij lotki'), findsOneWidget);
      camera.burst(3, 3);
      camera.burst(5, 1);
      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();
      expect(requests, 4);
      expect(find.textContaining('Wyjmij lotki'), findsOneWidget);
      expect(find.text('Gracz 2 · Lotka 1/3'), findsOneWidget);
      expect(find.text('Na tarczy nadal widać lotkę.'), findsOneWidget);
      expect(find.text('Potwierdź pustą tarczę'), findsNothing);

      camera.burst(2, 1);
      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();
      expect(requests, 5);
      expect(find.textContaining('Wyjmij lotki'), findsOneWidget);

      camera.emit(_frame(4, 0, isStable: false));
      await _tap(tester, find.text('Sprawdź pustą tarczę'));
      expect(requests, 5);
      expect(find.textContaining('Wyjmij lotki'), findsOneWidget);

      camera.burst(4, 0);
      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();
      expect(find.textContaining('Wyjmij lotki'), findsNothing);
      camera.burst(5, 1);
      await tester.pumpAndSettle();
      expect(requests, 7);
      expect(find.text('Gracz 2 · Lotka 2/3'), findsOneWidget);
      expect(find.text('501 pkt'), findsOneWidget);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets('a player can confirm an uncertain empty board', (tester) async {
    final camera = FakeCamera(tester);
    final api = DartApi(
      client: MockClient((req) async {
        expectSync(req.url.path, '/api/check-clear');
        return http.Response(
          '{"success":true,"calibrationId":"cal","boardStatus":"uncertain","reason":"residualChange"}',
          200,
        );
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      MaterialApp(
        home: MatchScreen(
          api: api,
          cameraBuilder: camera.build,
          calibration: LiveCalibration(
            BoardCalibration('cal', _photo(0)),
            _frame(0, 0),
          ),
          startingScore: 301,
          doubleOut: true,
        ),
      ),
    );

    for (var dart = 0; dart < 3; dart++) {
      await _tap(tester, find.text('Dodaj pudło'));
    }
    camera.burst(4, 0);
    await _tap(tester, find.text('Sprawdź pustą tarczę'));
    expect(find.textContaining('Wyjmij lotki'), findsOneWidget);
    await _tap(tester, find.text('Potwierdź pustą tarczę'));
    await _tap(tester, find.text('Anuluj'));
    expect(find.textContaining('Wyjmij lotki'), findsOneWidget);
    await _tap(tester, find.text('Potwierdź pustą tarczę'));
    await _tap(tester, find.text('Tarcza jest pusta'));
    expect(find.textContaining('Wyjmij lotki'), findsNothing);
    expect(find.text('Gracz 2 · Lotka 1/3'), findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('a periodic scan finds a dart the phone signature misses', (
    tester,
  ) async {
    final camera = FakeCamera(tester);
    var requests = 0;
    final api = DartApi(
      client: MockClient(
        (_) async => ++requests == 1 ? _noDart() : _detected(20),
      ),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      MaterialApp(
        home: MatchScreen(
          api: api,
          cameraBuilder: camera.build,
          calibration: LiveCalibration(
            BoardCalibration('cal', _photo(0)),
            _frame(0, 0),
          ),
          startingScore: 301,
          doubleOut: true,
        ),
      ),
    );

    camera.emit(_frame(1, 0, isStable: false));
    await tester.pump(const Duration(seconds: 2));
    expect(requests, 0);
    camera.burst(1, 0);
    await tester.pump(const Duration(seconds: 1));
    await tester.pumpAndSettle();
    expect(requests, 1);
    expect(find.text('Analiza nie znalazła nowej lotki.'), findsOneWidget);
    expect(find.text('Gracz 1 · Lotka 1/3'), findsOneWidget);

    camera.burst(2, 0);
    await tester.pump(const Duration(seconds: 3));
    await tester.pumpAndSettle();
    expect(requests, 2);
    expect(find.text('Zaliczono S20 · 20 pkt.'), findsOneWidget);
    expect(find.text('Gracz 1 · Lotka 2/3'), findsOneWidget);
    expect(find.text('301 pkt'), findsNWidgets(2));
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('manual scoring bypasses motion but validates camera geometry', (
    tester,
  ) async {
    final camera = FakeCamera(tester);
    const calibrationSource =
        'lens=back;raw=400x200;rotation=0;format=yuv420;crop=full;zoom=1';
    const compatibleSource =
        'zoom=1.0;crop=full;rotation=0;raw=400x200;lens=back;format=bgra8888';
    var requests = 0;
    final api = DartApi(
      client: MockClient((req) async {
        requests++;
        expectSync(req.url.path, '/api/score');
        final body = latin1.decode(req.bodyBytes);
        expectSync(body, isNot(contains('name="additionalFrames"')));
        expectSync(body, contains(compatibleSource));
        return _detected(4);
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      MaterialApp(
        home: MatchScreen(
          api: api,
          cameraBuilder: camera.build,
          calibration: LiveCalibration(
            BoardCalibration('cal', _photo(0, cameraFrame: calibrationSource)),
            _frame(0, 0, cameraFrame: calibrationSource),
          ),
          startingScore: 301,
          doubleOut: true,
        ),
      ),
    );

    camera.emit(
      _frame(1, 1, isStable: false, cameraFrame: 'lens=front;raw=400x200'),
    );
    await _tap(tester, find.text('Sprawdź tarczę'));
    expect(requests, 0);
    expect(find.textContaining('inną geometrię kamery'), findsOneWidget);
    expect(find.text('Gracz 1 · Lotka 1/3'), findsOneWidget);

    camera.emit(_frame(2, 0, isStable: false, cameraFrame: compatibleSource));
    await tester.pump(const Duration(seconds: 3));
    expect(requests, 0);
    await _tap(tester, find.text('Sprawdź tarczę'));
    expect(requests, 1);
    expect(find.text('Gracz 1 · Lotka 2/3'), findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets(
    'diagnostic button respects image geometry and recovers after a PNG failure',
    (tester) async {
      final camera = FakeCamera(tester);
      var requests = 0;
      final api = DartApi(
        client: MockClient((req) async {
          requests++;
          expectSync(req.method, 'POST');
          expectSync(req.url.path, '/api/score');
          expectSync(
            latin1.decode(req.bodyBytes),
            isNot(contains('name="additionalFrames"')),
          );
          return _detected(4);
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        MaterialApp(
          home: MatchScreen(
            api: api,
            cameraBuilder: camera.build,
            calibration: LiveCalibration(
              BoardCalibration('cal', _photo(0)),
              _frame(0, 0),
            ),
            startingScore: 301,
            doubleOut: true,
          ),
        ),
      );
      final button = find.text('Diagnostyka · wyślij klatkę');
      final signature = _frame(0, 0).signature;
      camera.emit(
        BoardFrame(
          signature,
          () async => throw StateError('bad PNG'),
          isStable: false,
        ),
      );
      await _tap(tester, button);
      expect(find.text('Błąd przetwarzania klatki kamery.'), findsOneWidget);

      camera.emit(
        BoardFrame(
          signature,
          () async => BoardPhoto(
            bytes: _photo(1).bytes,
            width: 399,
            height: 200,
            subtype: 'png',
          ),
          isStable: false,
        ),
      );
      await _tap(tester, button);
      expect(
        find.textContaining('Rozdzielczość zdjęć różni się'),
        findsOneWidget,
      );
      expect(requests, 0);

      camera.emit(_frame(1, 0, isStable: false));
      await _tap(tester, button);
      expect(requests, 1);
      expect(
        find.textContaining('Diagnostyka · odpowiedź serwera: S4'),
        findsOneWidget,
      );
      expect(find.text('Gracz 1 · Lotka 1/3'), findsOneWidget);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );
  testWidgets('an ambiguous pair is retried using the next stable frame', (
    tester,
  ) async {
    final camera = FakeCamera(tester);
    var requests = 0;
    final api = DartApi(
      client: MockClient((_) async {
        if (++requests == 1) {
          return http.Response(
            '{"success":true,"calibrationId":"cal","detected":false,'
            '"detectionStatus":"uncertain","detectionReason":"multipleCandidateTips"}',
            200,
          );
        }
        return _detected(4);
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      MaterialApp(
        home: MatchScreen(
          api: api,
          cameraBuilder: camera.build,
          calibration: LiveCalibration(
            BoardCalibration('cal', _photo(0)),
            _frame(0, 0),
          ),
          startingScore: 301,
          doubleOut: true,
        ),
      ),
    );

    camera.burst(1, 1);
    await tester.pumpAndSettle();
    expect(find.text('Gracz 1 · Lotka 1/3'), findsOneWidget);
    expect(find.textContaining('Niepewne położenie grotu'), findsOneWidget);
    camera.burst(2, 1);
    await tester.pump(const Duration(seconds: 3));
    await tester.pumpAndSettle();
    expect(requests, 2);
    expect(find.text('Zaliczono S4 · 4 pkt.'), findsOneWidget);
    expect(find.text('Gracz 1 · Lotka 2/3'), findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('a corrected dart and a second hit close to it both count', (
    tester,
  ) async {
    final camera = FakeCamera(tester);
    var requests = 0;
    final api = DartApi(
      client: MockClient((_) async {
        requests++;
        return _detected(
          11,
          boardHit: Offset(160 + requests.toDouble(), 505),
          geometry: requests == 1,
        );
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      MaterialApp(
        home: MatchScreen(
          api: api,
          cameraBuilder: camera.build,
          calibration: LiveCalibration(
            BoardCalibration('cal', _photo(0)),
            _frame(0, 0),
          ),
          startingScore: 301,
          doubleOut: true,
        ),
      ),
    );

    camera.burst(1, 1);
    await tester.pumpAndSettle();
    expect(find.text('Gracz 1 · Lotka 1/3'), findsOneWidget);
    expect(find.text('Potwierdź S11'), findsOneWidget);
    final marker = tester
        .widget<BoardPhotoView>(find.byType(BoardPhotoView))
        .markers
        .single;
    expect(marker.point, const Offset(200, 100));
    await _enterManualScore(tester, '4');
    expect(find.text('Gracz 1 · Lotka 2/3'), findsOneWidget);

    camera.emit(_frame(2, 2));
    await tester.pumpAndSettle();
    expect(requests, 2);
    expect(find.text('Zaliczono S11 · 11 pkt.'), findsOneWidget);
    expect(find.text('Gracz 1 · Lotka 3/3'), findsOneWidget);
    expect(find.text('301 pkt'), findsNWidgets(2));

    await _tap(tester, find.text('Dodaj pudło'));
    expect(find.text('286 pkt'), findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets(
    'a missed dart can be counted and a winning throw ends the turn',
    (tester) async {
      final camera = FakeCamera(tester);
      final api = DartApi(
        client: MockClient((_) async => throw StateError('unexpected request')),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        MaterialApp(
          home: Builder(
            builder: (context) => Scaffold(
              body: TextButton(
                onPressed: () => Navigator.push<void>(
                  context,
                  MaterialPageRoute(
                    builder: (_) => MatchScreen(
                      api: api,
                      cameraBuilder: camera.build,
                      calibration: LiveCalibration(
                        BoardCalibration('cal', _photo(0)),
                        _frame(0, 0),
                      ),
                      startingScore: 20,
                      doubleOut: false,
                    ),
                  ),
                ),
                child: const Text('Menu'),
              ),
            ),
          ),
        ),
      );
      await _tap(tester, find.text('Menu'));
      camera.emit(_frame(0, 0));
      await _tap(tester, find.text('Dodaj pudło'));
      expect(find.text('Gracz 1 · Lotka 2/3'), findsOneWidget);
      expect(find.text('20 pkt'), findsNWidgets(2));
      await _enterManualScore(tester, '20');
      expect(find.text('Koniec meczu'), findsOneWidget);
      expect(find.text('Wygrywa gracz 1'), findsOneWidget);
      await _tap(tester, find.text('Wróć do menu'));
      expect(find.text('Menu'), findsOneWidget);
    },
  );
}
