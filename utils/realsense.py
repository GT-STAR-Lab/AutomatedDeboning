import pyrealsense2 as rs
import numpy as np
import multiprocessing as mp
import time
import queue
import cv2
import threading

def camera_process_func(data_queue, resolution, stop_event):
    """
    This function runs in a completely separate process.
    It uses a non-blocking 'poll' loop to be highly responsive to the stop signal,
    ensuring a clean and fast shutdown.
    """
    print("[Camera Process] Started.")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, resolution[0], resolution[1], rs.format.z16, 30)
    config.enable_stream(rs.stream.color, resolution[0], resolution[1], rs.format.bgr8, 30)
    
    try:
        pipeline.start(config)

        # Camera warm-up
        # print("[Camera Process] Warming up...")
        # for _ in range(30):
        #     pipeline.wait_for_frames()
        print("[Camera Process] Ready.")

        while not stop_event.is_set():
            # Use a non-blocking poll for frames.
            frames = pipeline.poll_for_frames()

            if not frames:
                # If no frame is available, sleep briefly to prevent 100% CPU usage
                # and to be a good citizen to the OS scheduler.
                time.sleep(0.001)
                continue
            
            # Perform the data copy INSIDE this process
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue
            
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            try:
                # Use a non-blocking put to avoid getting stuck during shutdown.
                data_queue.put_nowait((depth_image, color_image))
            except queue.Full:
                # If the queue is full, we drop the frame and continue.
                # This ensures the loop keeps running and can check the stop_event.
                pass

    except Exception as e:
        print(f"[Camera Process] An error occurred: {e}")
    finally:
        pipeline.stop()
        print("[Camera Process] Stopped.")

class RealSenseSystem:
    def __init__(self, resolution = (640, 480), max_queue_size=50):
        """Initializes the multiprocessing and threading resources."""
        self.resolution = resolution
        self.data_queue = mp.Queue(maxsize=max_queue_size)
        self.stop_event = mp.Event() # For the camera process
        self.camera_process = mp.Process(
            target=camera_process_func, 
            args=(self.data_queue, self.resolution, self.stop_event)
        )
        self.image_list = []
        self.recording_thread = None
        self.stop_recording_event = threading.Event() # For the recording thread

    def start_capture(self):
        """Starts the camera process."""
        print("[Main Process] Starting camera process...")
        self.camera_process.start()

    def stop_capture(self):
        """Signals the camera process to stop and cleans up resources."""
        # Ensure recording thread is stopped first if it is running
        if self.recording_thread is not None and self.recording_thread.is_alive():
            self.stop_recording()

        print("[Main Process] Signalling camera process to stop...")
        self.stop_event.set()

        print("[Main Process] Waiting for camera process to join...")
        self.camera_process.join(timeout=5)

        if self.camera_process.is_alive():
            print("[Main Process] Camera process did not join cleanly. Terminating.")
            self.camera_process.terminate()
        
        # Clean out the queue after stopping
        while not self.data_queue.empty():
            try:
                self.data_queue.get_nowait()
            except queue.Empty:
                break
        
        print("[Main Process] Capture system stopped.")

    def _processing_loop(self):
        """The internal loop that gets frames from the queue and saves them."""
        self.image_list = []
        print("[Main Process] Recording thread started.")
        while not self.stop_recording_event.is_set():
            try:
                depth_image, color_image = self.data_queue.get(timeout=1.0)
                self.image_list.append([color_image, depth_image])
            except queue.Empty:
                if not self.camera_process.is_alive():
                    print("[Main Process] Camera process has stopped unexpectedly. Exiting recording loop.")
                    break
                continue
    
    def start_recording(self):
        """Starts the non-blocking recording thread."""
        if self.recording_thread is not None and self.recording_thread.is_alive():
            print("[Main Process] Already recording.")
            return

        self.stop_recording_event.clear()
        self.recording_thread = threading.Thread(target=self._processing_loop)
        self.recording_thread.start()

    def stop_recording(self):
        """Stops the recording thread and returns the captured images."""
        if self.recording_thread is None or not self.recording_thread.is_alive():
            print("[Main Process] No active recording to stop.")
            return []
        
        print("[Main Process] Signalling recording thread to stop...")
        self.stop_recording_event.set()
        self.recording_thread.join()
        print("[Main Process] Recording thread stopped.")
        return self.image_list


if __name__ == '__main__':
    # 'spawn' is the safest start method for multiprocessing, especially with hardware.
    # This MUST be inside the __main__ block.
    mp.set_start_method('spawn', force=True)

    # 1. Create an instance of the system
    recorder = RealSenseSystem()

    try:
        # 2. Start the camera capture process
        recorder.start_capture()

        # 3. Start the non-blocking recording
        recorder.start_recording()
        
        # 4. Do other work in the main thread while recording happens
        print("[Main Process] Recording has started. Now doing other work for 10 seconds...")
        time.sleep(10)
        
        # 5. Stop the recording and get the images
        recorded_images = recorder.stop_recording()

        print(f"[Main Process] Successfully captured {len(recorded_images)} images.")

    finally:
        # 6. Ensure a clean shutdown of the entire system
        recorder.stop_capture()
        print("Success")
    
    for image in recorded_images:
        cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
        cv2.imshow('RealSense', image[0])
        cv2.waitKey(30)