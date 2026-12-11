// boot_animation.h — the I.R.I.S. aperture that opens on start
//
// The logo is a hexagonal iris: six blades around a dark centre, with the
// letters I . R . I . S . under it. The blades open as the system wakes.
#ifndef IRIS_BOOT_ANIMATION_H
#define IRIS_BOOT_ANIMATION_H

namespace iris {

// Play the boot animation on stdout. It does nothing when stdout is not a
// terminal, when TERM is "dumb", or when IRIS_NO_ANIM is set.
void playBootAnimation(bool animate = true);

}  // namespace iris

#endif  // IRIS_BOOT_ANIMATION_H
