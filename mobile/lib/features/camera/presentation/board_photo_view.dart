import 'package:flutter/material.dart';

import '../board_photo.dart';

Rect containedPhotoBounds(Size photo, Size viewport) =>
    Alignment.center.inscribe(
      applyBoxFit(BoxFit.contain, photo, viewport).destination,
      Offset.zero & viewport,
    );

Offset? photoPixelAt(Offset position, Rect bounds, Size photo) {
  if (!bounds.contains(position)) return null;
  return Offset(
    (position.dx - bounds.left) * photo.width / bounds.width,
    (position.dy - bounds.top) * photo.height / bounds.height,
  );
}

class BoardPhotoView extends StatelessWidget {
  const BoardPhotoView({
    super.key,
    required this.photo,
    this.markers = const [],
    this.onPhotoTap,
  });

  final BoardPhoto photo;
  final List<({Offset point, String label})> markers;
  final ValueChanged<Offset>? onPhotoTap;

  @override
  Widget build(BuildContext context) => LayoutBuilder(
    builder: (context, constraints) {
      final bounds = containedPhotoBounds(photo.size, constraints.biggest);
      return GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTapDown: onPhotoTap == null
            ? null
            : (details) {
                final point = photoPixelAt(
                  details.localPosition,
                  bounds,
                  photo.size,
                );
                if (point != null) onPhotoTap!(point);
              },
        child: Stack(
          fit: StackFit.expand,
          children: [
            ColoredBox(
              color: Colors.black,
              child: Image.memory(photo.bytes, fit: BoxFit.contain),
            ),
            for (final marker in markers)
              if ((Offset.zero & photo.size).contains(marker.point))
                Positioned(
                  left:
                      bounds.left +
                      marker.point.dx * bounds.width / photo.width -
                      18,
                  top:
                      bounds.top +
                      marker.point.dy * bounds.height / photo.height -
                      18,
                  child: IgnorePointer(
                    child: Container(
                      width: 36,
                      height: 36,
                      alignment: Alignment.center,
                      decoration: BoxDecoration(
                        color: Colors.black54,
                        shape: BoxShape.circle,
                        border: Border.all(
                          color: Colors.lightGreenAccent,
                          width: 2,
                        ),
                      ),
                      child: Text(
                        marker.label,
                        style: const TextStyle(
                          color: Colors.white,
                          fontSize: 11,
                        ),
                      ),
                    ),
                  ),
                ),
          ],
        ),
      );
    },
  );
}
