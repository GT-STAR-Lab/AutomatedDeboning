import numpy as np
import cv2
import argparse
import pickle

    
    
def save_as_video(image_list, output_path, fps=30):
        """
        Saves a list of [color, depth] numpy arrays as a side-by-side video file.
        
        Args:
            image_list (list): The list of [color_image, depth_image] pairs.
            output_path (str): The path to save the output video file (e.g., "output.mp4").
            fps (int): The frames per second for the output video.
        """
        if not image_list:
            print("[Main Process] Image list is empty. Cannot save video.")
            return

        # Get frame dimensions from the first image pair to initialize the writer
        first_color_image = image_list[0][0]
        first_depth_image = image_list[0][1]

        # Convert raw depth (z16) to a visual format (8-bit colormap) for one frame
        # to determine the final video dimensions. alpha=0.03 is a good starting point for D400 series.
        depth_8bit = cv2.convertScaleAbs(first_depth_image, alpha=0.03)
        depth_colormap = cv2.applyColorMap(depth_8bit, cv2.COLORMAP_JET)

        # Stack the images to get the final frame shape
        combined_image = np.hstack((first_color_image, depth_colormap))
        height, width, _ = combined_image.shape
        
        # Define the codec for .mp4 and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"[Main Process] Saving {len(image_list)} frames to {output_path}...")
        
        for color_image, depth_image_raw in image_list:
            # Convert and colorize the depth data for each frame
            depth_8bit_frame = cv2.convertScaleAbs(depth_image_raw, alpha=0.03)
            depth_colormap_frame = cv2.applyColorMap(depth_8bit_frame, cv2.COLORMAP_JET)
            
            # Combine the color and colorized depth images
            final_frame = np.hstack((color_image, depth_colormap_frame))
            out.write(final_frame)
            
        out.release()
        print(f"[Main Process] Video saved successfully.")

def save_as_video_no_depth(image_list, output_path, fps=30):
        """
        Saves a list of [color, depth] numpy arrays as a side-by-side video file.
        
        Args:
            image_list (list): The list of [color_image, depth_image] pairs.
            output_path (str): The path to save the output video file (e.g., "output.mp4").
            fps (int): The frames per second for the output video.
        """
        if not image_list:
            print("[Main Process] Image list is empty. Cannot save video.")
            return

        # Get frame dimensions from the first image pair to initialize the writer
        first_image = image_list[0]

        # Stack the images to get the final frame shape
        height, width, _ = first_image.shape
        
        # Define the codec for .mp4 and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"[Main Process] Saving {len(image_list)} frames to {output_path}...")
        
        for image in image_list:
            
            out.write(image)
            
        out.release()
        print(f"[Main Process] Video saved successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', action='store', type=str)
    args = parser.parse_args()

    with open(args.image_dir, 'rb') as f:
        image_list = pickle.load(f)

    save_as_video(image_list, "media/real_chicken_cutting.mp4")