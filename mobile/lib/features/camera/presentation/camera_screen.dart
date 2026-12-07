import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../board_photo.dart';

typedef CaptureBoardPhoto = Future<BoardPhoto?> Function(
  BuildContext context, {
  required String title,
  required String instruction,
});

Future<BoardPhoto?> captureBoardPhoto(
  BuildContext context, {
  required String title,
  required String instruction,
}) => Navigator.of(context).push<BoardPhoto>(
  MaterialPageRoute(
    builder: (_) => CameraScreen(title: title, instruction: instruction),
  ),
);

class CameraScreen extends StatefulWidget {
  const CameraScreen({
    super.key,
    this.title = 'Dart-Agnan',
    this.instruction = 'Ustaw tarczę na środku kadru',
  });

  final String title;
  final String instruction;

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen>
    with WidgetsBindingObserver {
  CameraController? _controller;
  Future<void>? _closingCamera;
  BoardPhoto? _photo;
  bool _initializing = false;
  bool _isTakingPicture = false;
  String? _errorMessage;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    unawaited(_initializeCamera());
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive && _controller != null) {
      final controller = _controller!;
      setState(() => _controller = null);
      _closingCamera = controller.dispose();
      unawaited(_closingCamera);
    } else if (state == AppLifecycleState.resumed && _photo == null) {
      unawaited(_initializeCamera());
    }
  }

  Future<void> _initializeCamera() async {
    if (_initializing || _controller != null) return;
    setState(() {
      _initializing = true;
      _errorMessage = null;
    });
    CameraController? newController;
    try {
      await _closingCamera;
      if (!mounted) return;
      final cameras = await availableCameras();
      if (!mounted) return;
      if (cameras.isEmpty) throw StateError('Nie znaleziono kamery.');

      final backCamera = cameras.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );
      newController = CameraController(
        backCamera,
        ResolutionPreset.high,
        enableAudio: false,
      );
      await newController.initialize();
      await newController.lockCaptureOrientation(DeviceOrientation.portraitUp);
      if (!mounted) return;
      setState(() => _controller = newController);
    } catch (error) {
      if (mounted) {
        setState(
          () => _errorMessage = 'Nie udało się uruchomić kamery: $error',
        );
      }
    } finally {
      if (!mounted || !identical(_controller, newController)) {
        await newController?.dispose();
      }
      if (mounted) setState(() => _initializing = false);
    }
  }

  Future<void> _takePicture() async {
    final controller = _controller;
    if (controller == null ||
        !controller.value.isInitialized ||
        _isTakingPicture) {
      return;
    }
    setState(() => _isTakingPicture = true);
    try {
      final file = await controller.takePicture();
      final photo = await BoardPhoto.decode(await file.readAsBytes());
      if (mounted) setState(() => _photo = photo);
    } catch (error) {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('Błąd zdjęcia: $error')));
      }
    } finally {
      if (mounted) setState(() => _isTakingPicture = false);
    }
  }

  void _retakePicture() {
    setState(() => _photo = null);
    unawaited(_initializeCamera());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    unawaited(_controller?.dispose());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    backgroundColor: Colors.black,
    appBar: AppBar(
      title: Text(widget.title),
      centerTitle: true,
      backgroundColor: Colors.black,
      foregroundColor: Colors.white,
    ),
    body: SafeArea(
      child: Column(
        children: [
          if (_photo == null)
            Padding(
              padding: const EdgeInsets.all(16),
              child: Text(
                widget.instruction,
                style: const TextStyle(color: Colors.white),
              ),
            ),
          Expanded(child: Center(child: _buildPreview())),
          Padding(padding: const EdgeInsets.all(16), child: _buildControls()),
        ],
      ),
    ),
  );

  Widget _buildPreview() {
    final photo = _photo;
    if (photo != null) return Image.memory(photo.bytes, fit: BoxFit.contain);

    final error = _errorMessage;
    if (error != null) {
      return Padding(
        padding: const EdgeInsets.all(20),
        child: Text(error, style: const TextStyle(color: Colors.white)),
      );
    }
    final controller = _controller;
    if (controller == null) return const CircularProgressIndicator();
    return CameraPreview(controller);
  }

  Widget _buildControls() {
    final photo = _photo;
    if (photo != null) {
      return Wrap(
        spacing: 12,
        alignment: WrapAlignment.center,
        children: [
          OutlinedButton(onPressed: _retakePicture, child: const Text('Ponów')),
          FilledButton(
            onPressed: () => Navigator.pop(context, photo),
            child: const Text('Użyj zdjęcia'),
          ),
        ],
      );
    }
    if (_errorMessage != null) {
      return FilledButton(
        onPressed: _initializeCamera,
        child: const Text('Ponów uruchomienie kamery'),
      );
    }
    return FilledButton.icon(
      onPressed: _controller == null || _isTakingPicture ? null : _takePicture,
      icon: const Icon(Icons.camera_alt),
      label: Text(_isTakingPicture ? 'Robienie zdjęcia…' : 'Zrób zdjęcie'),
    );
  }
}
