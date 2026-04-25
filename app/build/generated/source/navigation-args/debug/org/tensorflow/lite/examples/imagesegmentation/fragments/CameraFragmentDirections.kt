package org.tensorflow.lite.examples.imagesegmentation.fragments

import androidx.navigation.ActionOnlyNavDirections
import androidx.navigation.NavDirections
import org.tensorflow.lite.examples.imagesegmentation.R

public class CameraFragmentDirections private constructor() {
  public companion object {
    public fun actionCameraToPermissions(): NavDirections =
        ActionOnlyNavDirections(R.id.action_camera_to_permissions)
  }
}
