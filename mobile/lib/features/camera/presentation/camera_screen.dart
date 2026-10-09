
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  CameraController? _controller;
  XFile? _photo;

  bool _isTakingPicture = false;
  bool _isAccepted = false;
  String? _errorMessage;

  @override
  void initState() {
    super.initState();
    _initializeCamera();
  }

  Future<void> _initializeCamera() async {
    CameraController? newController;

    try {
      final cameras = await availableCameras();

      if (cameras.isEmpty) {
        throw Exception('Nie znaleziono kamery');
      }

      final backCamera = cameras.firstWhere(
        (camera) =>
            camera.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );

      newController = CameraController(
        backCamera,
        ResolutionPreset.high,
        enableAudio: false,
      );

      await newController.initialize();

      if (!mounted) {
        await newController.dispose();
        return;
      }

      setState(() {
        _controller = newController;
        _errorMessage = null;
      });
    } catch (e) {
      await newController?.dispose();

      if (!mounted) return;

      setState(() {
        _errorMessage = 'Nie udało się uruchomić kamery: $e';
      });
    }
  }

  Future<void> _takePicture() async {
    final controller = _controller;

    if (controller == null ||
        !controller.value.isInitialized ||
        _isTakingPicture) {
      return;
    }

    setState(() {
      _isTakingPicture = true;
    });

    try {
      final photo = await controller.takePicture();

      if (!mounted) return;

      setState(() {
        _photo = photo;
        _isAccepted = false;
      });
    } catch (e) {
      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Błąd zdjęcia: $e')),
      );
    } finally {
      if (mounted) {
        setState(() {
          _isTakingPicture = false;
        });
      }
    }
  }

  void _retakePicture() {
    setState(() {
      _photo = null;
      _isAccepted = false;
    });
  }

  void _acceptPicture() {
    setState(() {
      _isAccepted = true;
    });
  }

  @override
  void dispose() {
    _controller?.dispose();
    super.dispose();
  }

  
@override
Widget build(BuildContext context) {
  return Scaffold(
    backgroundColor: Colors.black,
    appBar: AppBar(
      title: const Text('Dart-Agnan'),
      centerTitle: true,
      backgroundColor: Colors.black,
      foregroundColor: Colors.white,
    ),
    body: SafeArea(
      child: Stack(
        fit: StackFit.expand,
        children: [
          // Obraz z kamery lub wykonane zdjęcie
          _buildPreview(),

          // Wskazówka dla użytkownika
          if (_photo == null)
            Positioned(
              top: 20,
              left: 16,
              right: 16,
              child: Center(
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 16,
                    vertical: 10,
                  ),
                  decoration: BoxDecoration(
                    color: Colors.black54,
                    borderRadius: BorderRadius.circular(20),
                  ),
                  child: const Text(
                    'Ustaw tarczę na środku kadru',
                    style: TextStyle(color: Colors.white),
                  ),
                ),
              ),
            ),

          // Przyciski na dole ekranu
          Positioned(
            bottom: 24,
            left: 16,
            right: 16,
            child: _buildControls(),
          ),
        ],
      ),
    ),
  );
}


  Widget _buildPreview() {
    if (_photo != null) {
      return Image.file(
        File(_photo!.path),
        fit: BoxFit.contain,
      );
    }

    if (_errorMessage != null) {
      return Padding(
        padding: const EdgeInsets.all(20),
        child: Text(
          _errorMessage!,
          textAlign: TextAlign.center,
        ),
      );
    }

    final controller = _controller;

    if (controller == null || !controller.value.isInitialized) {
      return const CircularProgressIndicator();
    }

    return AspectRatio(
      aspectRatio: controller.value.aspectRatio,
      child: CameraPreview(controller),
    );
  }

  Widget _buildControls() {
    if (_photo == null) {
      return FilledButton.icon(
        onPressed: _isTakingPicture ? null : _takePicture,
        icon: const Icon(Icons.camera_alt),
        label: Text(
          _isTakingPicture ? 'Robienie zdjęcia...' : 'Zrób zdjęcie',
        ),
      );
    }

    if (_isAccepted) {
      return Column(
        children: [
          const Text(
            'Zdjęcie zatwierdzone! Gotowe do analizy.',
          ),
          const SizedBox(height: 12),
          OutlinedButton(
            onPressed: _retakePicture,
            child: const Text('Zrób nowe zdjęcie'),
          ),
        ],
      );
    }

    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceEvenly,
      children: [
        OutlinedButton(
          onPressed: _retakePicture,
          child: const Text('Ponów'),
        ),
        FilledButton(
          onPressed: _acceptPicture,
          child: const Text('Zatwierdź'),
        ),
      ],
    );
  }
}
