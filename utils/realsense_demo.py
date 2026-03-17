## License: Apache 2.0. See LICENSE file in root directory.
## Copyright(c) 2015-2017 Intel Corporation. All Rights Reserved.

###############################################
##      Open CV and Numpy integration        ##
###############################################

import pyrealsense2 as rs
import numpy as np
import cv2
import os

# Configure depth and color streams
pipeline = rs.pipeline()
config = rs.config()

# Get device product line for setting a supporting resolution
pipeline_wrapper = rs.pipeline_wrapper(pipeline)
pipeline_profile = config.resolve(pipeline_wrapper)
device = pipeline_profile.get_device()
device_product_line = str(device.get_info(rs.camera_info.product_line))

found_rgb = False
for s in device.sensors:
    if s.get_info(rs.camera_info.name) == 'RGB Camera':
        found_rgb = True
        break
if not found_rgb:
    print("The demo requires Depth camera with Color sensor")
    exit(0)

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Start streaming
pipeline.start(config)
index = 0

image_list = []

try:
    while True:

        # Wait for a coherent pair of frames: depth and color
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        # Convert images to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())
        print(depth_image)
        color_image = np.asanyarray(color_frame.get_data())

        image_directory = os.path.join(os. getcwd(),'color') + '/'
        depth_directory = os.path.join(os.getcwd(), 'depth') + '/'
        depth_color_map_directory = os.path.join(os.getcwd(), 'depth_colormap') + '/'

        # Apply colormap on depth image (image must be converted to 8-bit per pixel first)
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image.copy(), alpha=0.5), cv2.COLORMAP_JET)

        depth_colormap_dim = depth_colormap.shape
        color_colormap_dim = color_image.shape

        # If depth and color resolutions are different, resize color image to match depth image for display
        if depth_colormap_dim != color_colormap_dim:
            resized_color_image = cv2.resize(color_image, dsize=(depth_colormap_dim[1], depth_colormap_dim[0]), interpolation=cv2.INTER_AREA)
            images = np.hstack((resized_color_image, depth_colormap))
        else:
            images = np.hstack((color_image, depth_colormap))

        image_list.append(images)

        # # Save images
        # save_depth = cv2.imwrite(depth_directory + str(index) + '.png', depth_image)
        # # np.save(depth_directory + str(index) + '.png', depth_image)
        # save_color = cv2.imwrite(image_directory + str(index) + '.png', color_image)
        # save_depth_color_map = cv2.imwrite(depth_color_map_directory + str(index) + '.png', depth_colormap)
        # if not save_color or not save_depth_color_map:
        #     print("failed")
        #     break

        # Show images
        cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
        cv2.imshow('RealSense', images)
        # cv2.imshow('raw depth', depth_image)
        index += 1
        print(index)
        if cv2.waitKey(1) == ord('q'):
            break

finally:

    # Stop streaming
    pipeline.stop()