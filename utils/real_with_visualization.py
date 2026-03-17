
import pickle
import numpy as np
import argparse
import cv2
from utils.save_video import save_as_video_no_depth

import taichi as ti
from scipy.spatial.transform import Rotation
from utils.visualize_reality import RealityVisualizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', action='store', type=str)
    parser.add_argument('--image_dir', action='store', type=str)
    parser.add_argument('--output_dir', action='store', type=str)
    args = parser.parse_args()

    ti.init(arch=ti.cuda)

    with open(args.image_dir, 'rb') as f:
        image_list = pickle.load(f)

    # Get rid of the camera initializing images
    image_list = image_list[20:]
    print(image_list[0][0].shape)

    # rand_shift = eval(args.shift)
    visualizer = RealityVisualizer(args.data_dir, res = (1280, 720), record_image = True)

    visualizer.visualize()

    print("real images length: ", len(image_list) + 20)
    visualize_images = visualizer.output_images()
    print("visualize images length: ", len(visualize_images))
    # Do the same as real image list
    visualize_images = visualize_images[30:]

    # test_img = visualize_images[200]
    # test_img = np.flip(np.transpose(test_img, (1, 0, 2)), 0)
    # bgr_array = cv2.cvtColor(test_img, cv2.COLOR_RGB2BGR)
    # cv2.imshow("visualize", bgr_array)
    # cv2.waitKey(0)

    # cv2.imshow("real", image_list[100][0])
    # cv2.waitKey(0)
    
    image_length = 120

    stacked_image_list = []
    real_length = len(image_list)
    visual_length = len(visualize_images)
    real_interval = real_length / image_length
    visual_interval = visual_length / image_length
    
    for i in range(image_length):
        # Pre-processing visualize image because color order and width-height order are different
        vis_img = visualize_images[round(visual_interval * i)]
        vis_img = np.flip(np.transpose(vis_img, (1, 0, 2)), 0)
        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
        vis_img = vis_img * 255
        vis_img = vis_img.astype(np.uint8)
        stacked_image_list.append(np.hstack((image_list[round(real_interval * i)][0], vis_img)))

    save_as_video_no_depth(stacked_image_list, args.output_dir)