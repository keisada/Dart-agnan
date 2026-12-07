import 'dart:collection';
import 'dart:convert';

import 'package:dart_agnan/dart_api.dart';
import 'package:dart_agnan/features/camera/board_photo.dart';
import 'package:dart_agnan/features/camera/presentation/board_photo_view.dart';
import 'package:dart_agnan/features/match/match_screen.dart';
import 'package:dart_agnan/main.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

const _frames = [
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEElEQVR4nGP8z4AATEhsBgAZNQEDGy9LEgAAAABJRU5ErkJggg==',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEklEQVR4nGNkaGCAAyYEk4EBAAxOAIQ6VnjJAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAFElEQVR4nGNkYPjPAANMcBYDAwMAFzcBA2gDZRsAAAAASUVORK5CYII=',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEklEQVR4nGP8/58BDpgQTAYGADEdAgLG4pxbAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAFElEQVR4nGP8//8/AwwwwVkMDAwASAYDAQpbw8oAAAAASUVORK5CYII=',
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAEklEQVR4nGP8v5QBDpgQTAYGACitAaiV8ys5AAAAAElFTkSuQmCC',
];

BoardPhoto _frame(int index) => BoardPhoto(
  bytes: base64Decode(_frames[index]),
  width: 400,
  height: 200,
  subtype: 'png',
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
    'calibration, retake, manual fallback and a fresh baseline on player change',
    (tester) async {
      final photos = [
        _frame(0),
        _frame(1),
        _frame(2),
        _frame(3),
        _frame(4),
        _frame(5),
        _frame(1),
      ];
      final queue = Queue<BoardPhoto>.of(photos);
      final captures = <String>[];
      final pairs = [(0, 1), (0, 2), (2, 3), (3, 4), (5, 6)];
      var requests = 0;
      Map<String, dynamic>? calibrationBody;
      final api = DartApi(
        client: MockClient((req) async {
          if (req.url.path == '/api/calibrate') {
            calibrationBody = jsonDecode(req.body) as Map<String, dynamic>;
            return http.Response('{"success":true,"calibrationId":"cal"}', 200);
          }
          expect(req.url.path, '/api/score');
          final (before, after) = pairs[requests];
          final body = latin1.decode(req.bodyBytes);
          final parts = body.split('name="before"')[1].split('name="after"');
          expect(parts[0], contains(latin1.decode(photos[before].bytes)));
          expect(parts[1], contains(latin1.decode(photos[after].bytes)));
          if (before == 0) {
            expect(body, isNot(contains('name="reference"')));
          } else {
            final reference = body.split('name="reference"')[1];
            expect(reference, contains(latin1.decode(photos[0].bytes)));
          }
          requests++;
          if (requests == 2) {
            return http.Response.bytes(
              utf8.encode('{"detail":"Nie udało się wyrównać zdjęć"}'),
              422,
            );
          }
          final points = switch (requests) {
            1 => 60,
            4 => 10,
            _ => 0,
          };
          return http.Response(
            jsonEncode({
              'success': true,
              'calibrationId': 'cal',
              'detected': true,
              'detectionStatus': 'detected',
              'field': points == 60 ? 'T20' : (points == 0 ? 'MISS' : 'S10'),
              'sector': points == 60 ? 20 : points,
              'multiplier': points == 60 ? 3 : (points == 0 ? 0 : 1),
              'score': points,
              'tipSource': requests == 1 ? 'geometry' : 'model',
            }),
            200,
          );
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        MyApp(
          api: api,
          capturePhoto: (_, {required title, required instruction}) async {
            captures.add(title);
            return queue.removeFirst();
          },
        ),
      );

      await _tap(tester, find.text('Nowa gra'));
      await _tap(tester, find.text('501'));
      await _tap(tester, find.text('Przejdź do kalibracji'));
      await _tap(tester, find.text('Zrób zdjęcie tarczy'));
      final viewport = tester.getRect(find.byType(BoardPhotoView));
      final bounds = containedPhotoBounds(
        photos.first.size,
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
      await _tap(tester, find.text('Zatwierdź kalibrację'));

      expect(calibrationBody!['imageWidth'], 400);
      expect(calibrationBody!['imageHeight'], 200);
      final sent = calibrationBody!['points'] as List;
      expect(sent[0]['x'], closeTo(220, 0.01));
      expect(sent[0]['y'], closeTo(20, 0.01));
      expect(sent[1]['x'], closeTo(360, 0.01));
      expect(sent[2]['y'], closeTo(180, 0.01));
      expect(sent[3]['x'], closeTo(40, 0.01));
      expect(find.text('Rozgrywka 501'), findsOneWidget);

      await _tap(tester, find.text('Zrób zdjęcie po rzucie'));
      expect(find.text('Wynik z analizy: 60 pkt'), findsOneWidget);
      expect(
        find.text(
          'Grot oszacowano z kształtu lotki. Sprawdź zaznaczony punkt.',
        ),
        findsOneWidget,
      );
      expect(find.text('501 pkt'), findsNWidgets(2));
      await _tap(tester, find.text('Ponów zdjęcie po rzucie'));
      expect(find.text('Nie udało się wyrównać zdjęć'), findsOneWidget);
      expect(find.text('501 pkt'), findsNWidgets(2));
      await _enterManualScore(tester, '20');
      expect(find.text('501 pkt'), findsNWidgets(2));
      await _tap(tester, find.text('Zatwierdź rzut'));
      expect(find.text('481 pkt'), findsOneWidget);

      await _tap(tester, find.text('Zrób zdjęcie po rzucie'));
      expect(find.text('Wynik z analizy: 0 pkt'), findsOneWidget);
      await _tap(tester, find.text('Zatwierdź rzut'));
      await _tap(tester, find.text('Zrób zdjęcie po rzucie'));
      await _tap(tester, find.text('Zatwierdź rzut'));
      expect(find.text('471 pkt'), findsOneWidget);
      expect(find.text('Gracz 2 · Lotka 1/3'), findsOneWidget);
      await _tap(tester, find.text('Zrób zdjęcie przed rzutem'));
      await _tap(tester, find.text('Zrób zdjęcie po rzucie'));
      expect(captures, [
        'Zdjęcie do kalibracji',
        ...List.filled(4, 'Zdjęcie po rzucie'),
        'Zdjęcie przed rzutem',
        'Zdjęcie po rzucie',
      ]);
      expect(requests, 5);
    },
  );

  testWidgets('finishing a match shows the winner and returns to the menu', (
    tester,
  ) async {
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
                    capturePhoto: (
                      _, {
                      required title,
                      required instruction,
                    }) async => null,
                    calibration: BoardCalibration('cal', _frame(0)),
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
    await _enterManualScore(tester, '20');
    expect(find.text('20 pkt'), findsNWidgets(2));
    await _tap(tester, find.text('Zatwierdź rzut'));
    expect(find.text('Koniec meczu'), findsOneWidget);
    expect(find.text('Wygrywa gracz 1'), findsOneWidget);
    await _tap(tester, find.text('Wróć do menu'));
    expect(find.text('Menu'), findsOneWidget);
  });
}
