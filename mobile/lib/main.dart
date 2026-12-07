import 'package:flutter/material.dart';

import 'dart_api.dart';
import 'features/calibration_screen.dart';
import 'features/camera/presentation/camera_screen.dart';
import 'features/match/match_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MyApp());
}

class MyApp extends StatefulWidget {
  const MyApp({super.key, this.api, this.capturePhoto = captureBoardPhoto});

  final DartApi? api;
  final CaptureBoardPhoto capturePhoto;

  @override
  State<MyApp> createState() => _MyAppState();
}

class _MyAppState extends State<MyApp> {
  late final DartApi _api = widget.api ?? DartApi();

  @override
  void dispose() {
    if (widget.api == null) _api.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Dart-Agnan',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.green),
        useMaterial3: true,
      ),
      home: _HomeScreen(api: _api, capturePhoto: widget.capturePhoto),
    );
  }
}

class _HomeScreen extends StatelessWidget {
  const _HomeScreen({required this.api, required this.capturePhoto});

  final DartApi api;
  final CaptureBoardPhoto capturePhoto;

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Dart-Agnan')),
    body: Center(
      child: FilledButton.icon(
        onPressed: () => Navigator.push<void>(
          context,
          MaterialPageRoute(
            builder: (_) =>
                _GameSetupScreen(api: api, capturePhoto: capturePhoto),
          ),
        ),
        icon: const Icon(Icons.play_arrow),
        label: const Text('Nowa gra'),
      ),
    ),
  );
}

class _GameSetupScreen extends StatefulWidget {
  const _GameSetupScreen({required this.api, required this.capturePhoto});

  final DartApi api;
  final CaptureBoardPhoto capturePhoto;

  @override
  State<_GameSetupScreen> createState() => _GameSetupScreenState();
}

class _GameSetupScreenState extends State<_GameSetupScreen> {
  int _startingScore = 301;
  bool _doubleOut = true;
  bool _starting = false;

  Future<void> _start() async {
    if (_starting) return;
    setState(() => _starting = true);
    final calibration = await Navigator.push<BoardCalibration>(
      context,
      MaterialPageRoute(
        builder: (_) => CalibrationScreen(
          api: widget.api,
          capturePhoto: widget.capturePhoto,
        ),
      ),
    );
    if (!mounted) return;
    if (calibration == null) {
      setState(() => _starting = false);
      return;
    }
    Navigator.pushReplacement<void, void>(
      context,
      MaterialPageRoute(
        builder: (_) => MatchScreen(
          api: widget.api,
          capturePhoto: widget.capturePhoto,
          calibration: calibration,
          startingScore: _startingScore,
          doubleOut: _doubleOut,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Konfiguracja gry')),
    body: SafeArea(
      child: ListView(
        padding: const EdgeInsets.all(24),
        children: [
          Text(
            'Punkty początkowe',
            style: Theme.of(context).textTheme.titleLarge,
          ),
          const SizedBox(height: 12),
          SegmentedButton<int>(
            segments: const [
              ButtonSegment(value: 301, label: Text('301')),
              ButtonSegment(value: 501, label: Text('501')),
            ],
            selected: {_startingScore},
            onSelectionChanged: _starting
                ? null
                : (selection) =>
                      setState(() => _startingScore = selection.single),
          ),
          const SizedBox(height: 12),
          SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Zakończenie na double'),
            subtitle: const Text(
              'Ostatnia lotka musi trafić w double lub bull 50.',
            ),
            value: _doubleOut,
            onChanged: _starting
                ? null
                : (value) => setState(() => _doubleOut = value),
          ),
          const SizedBox(height: 12),
          FilledButton(
            onPressed: _starting ? null : _start,
            child: const Text('Przejdź do kalibracji'),
          ),
        ],
      ),
    ),
  );
}
