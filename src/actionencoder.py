import numpy as np
import cv2

def get_binary_motion_signal(video, threshold=10, filter_window=None):
    """This function computes the binary motion signal of a video
    
    Args:
        video (np.array): video data
        threshold (int): threshold value for the binary motion signal
        
    Returns:
        np.array: binary motion signal
    """
    binary = np.zeros((video.shape[0], video.shape[1], video.shape[2]))
    for i in range(video.shape[0]):
        if i == 0:
            continue
        
        # Get the current frame and the previous frame
        frame_t_1 = cv2.cvtColor(video[i-1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        frame_t = cv2.cvtColor(video[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        if filter_window is not None:
            # Filter the frames first to remove unwanted motion
            frame_t_1 = cv2.GaussianBlur(frame_t_1, filter_window, 0)
            frame_t = cv2.GaussianBlur(frame_t, filter_window, 0)
        
        # Get the difference between the two frames
        binary[i] = np.where((frame_t - frame_t_1) >= threshold, 1, 0)
        
        # Do an Opening (erosion followed by dilation) to remove salt-and-pepper noise
        kernel = np.ones((2, 2), np.uint8)
        binary[i] = cv2.morphologyEx(binary[i], cv2.MORPH_OPEN, kernel)

    return binary

def get_motion_history_image(binary_video, tau=20):
    """This function computes the motion history image of a video
    
    Args:
        binary_video (np.array): binary_video data
        tau (int): threshold value for the motion history image
        
    Returns:
        np.array: motion history image
    """
    mhi = np.zeros(binary_video.shape, dtype=np.float32)
    for i in range(binary_video.shape[0]):
        mhi[i] = np.where(binary_video[i] > 0, 
                          tau, 
                          np.clip(a=mhi[i-1]-1, a_min=0, a_max=tau) if i > 0 else 0)
    # Finally, normalize the MHI so that the highest value (tau) is 255
    mhi = (mhi.astype(np.float32) * 255.0 / tau).astype(np.uint8)
    return mhi

def get_motion_energy_image(mhi_video):
    """This function computes the motion energy image of a video
    
    Args:
        mhi_video (np.array): motion history image data
        
    Returns:
        np.array: motion history image
    """
    # set mei to 1 if a pixel in the MHI is greater than 0
    mei = mhi_video > 0
    # Normalize the MEI so that the highest value is 255
    mei = (mei.astype(np.float32) * 255.0).astype(np.uint8)
    return mei

class ActionEncoder:
    """
    This class is used to encode a video data into its temporal features - 
    Motion History Image, Motion Energy Image, and Hu Moments.    
    """
    
    def __init__(self, tau_min:int=20, tau_max:int=25, binary_image_threshold:int=10, filter_window=(5,5)):
        """
        Initialize the ActionEncoder object
        
        Args:
        - tau (int): threshold value for the motion history image
        - threshold (int): threshold value for the binary motion signal
        - filter_window (tuple): filter window size for Gaussian blur
        """
        if tau_min > tau_max:
            raise ValueError("tau_min should be less than tau_max")
        if filter_window is not None and len(filter_window) != 2:
            raise ValueError("filter_window should be a tuple of 2 integers")
        
        self.tau_max = tau_max
        self.tau_n_windows = tau_max - tau_min + 1
        self.binary_image_threshold = binary_image_threshold
        self.filter_window = filter_window
        
        # Initialize the last computed features to None
        self.bmi = None
        self.mhi_tau_max = None
        self.hu_moments = None
        self.frame_count = 0
        self.last_frame = None

    def calculate_binary_motion_signal_(self, frame):
        """Computes the binary motion signal given current frame
        
        Args:
            video (np.array): video data
            
        Returns:
            np.array: binary motion signal  (normalized to 255)
        """
        # Convert the frame to grayscale
        frame_t_1 = cv2.cvtColor(self.last_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        frame_t = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        if self.filter_window is not None:
            # Filter the frames first to remove unwanted motion
            frame_t_1 = cv2.GaussianBlur(frame_t_1, self.filter_window, 0)
            frame_t = cv2.GaussianBlur(frame_t, self.filter_window, 0)
            
        # Get the difference between the two frames
        bmi = np.where((frame_t - frame_t_1) >= self.binary_image_threshold, 1, 0).astype(np.float32)

        # Do an Opening (erosion followed by dilation) to remove salt-and-pepper noise
        kernel = np.ones((2, 2), np.uint8)
        bmi = cv2.morphologyEx(bmi, cv2.MORPH_OPEN, kernel).astype(np.uint8)

        return (bmi * 255).astype(np.uint8)
    
    def calculate_motion_history_image_(self, bmi):
        """Computes the max motion history image given the binary motion signal.
        
        Args:
            bmi (np.array): binary motion signal
            
        Returns:
            np.array: motion history images corresponding to tau_max.
                      The pixels with motion are set to tau_max, 
                      while the rest are decremented by 1 to represent the history. 
        """
        # we convert the last_mhi to float32 to avoid overflow when subtracting 1
        last_mhi = self.mhi_tau_max.astype(np.float32)
        mhi = np.where(bmi > 0, 
                       self.tau_max, 
                       np.clip(a=last_mhi-1, a_min=0, a_max=self.tau_max))
        return mhi.astype(np.uint8)
    
    def get_frame_count(self):
        """
        Get the number of frames processed
        
        Returns:
        - int: number of frames processed
        """
        return self.frame_count
    
    def get_last_frame(self):
        """
        Get the last frame processed
        
        Returns:
        - np.array: last frame processed
        """
        return self.last_frame

    def process_frame(self, frame):
        """
        Process the frame and compute the temporal features.
        
        This updates the temporal features of the video based on the current frame.

        Args:
        - frame (np.array): video frame (RGB image)
        
        Returns
        - None
        """
        
        if frame is None:
            raise ValueError("frame cannot be None")
        if frame.ndim != 3:
            raise ValueError("Expected frame of dimension 3, got {}".format(frame.shape))

        # Initialize the first frame
        if self.frame_count == 0:
            self.bmi = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
            self.mhi_tau_max = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        else:
            # Compute the binary motion signal
            self.bmi = self.calculate_binary_motion_signal_(frame)
            # Compute the motion history image
            self.mhi_tau_max = self.calculate_motion_history_image_(self.bmi)
        
        # Store the current frame
        self.last_frame = frame
        self.frame_count += 1

    def get_binary_motion_signal(self):
        """
        Get the binary motion signal of the video
        
        Returns:
        - np.array: binary motion signal  (normalized to 255)
        """
        return self.bmi
    
    def get_motion_history_images(self):
        """
        Get the current motion history images of the latest frame.
        This returns multiple motion history images corresponding to tau_min to tau_max.
        Each MHI is normalized so that the highest value (tau_max) is 255.
        
        The algorithm is taken from the paper:
        Bobick, A. F., & Davis, J. W. (2001). The recognition of human movement using temporal templates.

        Returns:
        - np.array: motion history images of shape (tau_max-tau_min+1, n_rows, n_cols)
                    The first MHI corresponds to the MHI at tau_max, the second MHI corresponds to tau_max-1, and so on.
        """
        mhis = np.zeros((self.tau_n_windows, self.mhi_tau_max.shape[0], self.mhi_tau_max.shape[1]), dtype=np.float32)
        for d_tau in range(0, self.tau_n_windows):
            mhi = np.where(self.mhi_tau_max.astype(np.float32) > d_tau, self.mhi_tau_max - d_tau, 0)
            mhis[d_tau] = (mhi * 255.0 / (self.tau_max - d_tau))
        return mhis.astype(np.uint8)

    @staticmethod
    def get_motion_energy_images(mhi):
        """
        Get the motion energy image from the motion history image
        
        Args:
        - mhi (np.array): motion history image
                
        Returns:
        - np.array: motion energy image corresponding to the MHI
        """
        return np.where(mhi > 0, 255, 0).astype(np.uint8)

    @staticmethod
    def calculate_hu_moments(images):
        """
        Calculate the seven Hu moments for each input image.

        This internally uses the cv2.moments function to calculate the centralized moments
        that is then used to calculate the Hu moments.

        Args:
        - image: np.array of shape (n_images, n_rows, n_cols)
        
        Returns:
        - np.array of shape (n_images, 7): Array of seven Hu moments for each image
        """
        hu_moments = np.zeros((images.shape[0], 7))
        
        for i in range(images.shape[0]):
            moments = cv2.moments(images[i])
            eta_20 = moments["nu20"]
            eta_02 = moments["nu02"]
            eta_30 = moments["nu30"]
            eta_12 = moments["nu12"]
            eta_21 = moments["nu21"]
            eta_03 = moments["nu03"]
            eta_n11 = moments["nu11"]

            eta_20_p02 = eta_20 + eta_02
            eta_20_n02 = eta_20 - eta_02
            eta_30_n12 = eta_30 - 3 * eta_12
            eta_21_n03 = 3 * eta_21 - eta_03
            eta_30_p12 = eta_30 + eta_12
            eta_21_p03 = eta_21 + eta_03

            phi_1 = eta_20_p02
            phi_2 = (eta_20_n02 ** 2) + 4 * (eta_n11 ** 2)
            phi_3 = (eta_30_n12 ** 2) + (eta_21_n03 ** 2)
            phi_4 = (eta_30_p12 ** 2) + (eta_21_p03 ** 2)
            phi_5 = eta_30_n12 * eta_30_p12 * ((eta_30_p12 ** 2) - 3 * (eta_21_p03 ** 2)) + \
                    eta_21_n03 * eta_21_p03 * ((3 * (eta_30_p12 ** 2)) - (eta_21_p03 ** 2))
            phi_6 = eta_20_n02 * ((eta_30_p12 ** 2) - (eta_21_p03 ** 2)) + \
                    4 * eta_n11 * eta_30_p12 * eta_21_p03
            phi_7 = eta_21_n03 * eta_30_p12 * ((eta_30_p12 ** 2) - 3 * (eta_21_p03 ** 2)) - \
                    eta_30_n12 * eta_21_p03 * ((3 * (eta_30_p12 ** 2)) - (eta_21_p03 ** 2))
            hu_moments[i] = np.array([phi_1, phi_2, phi_3, phi_4, phi_5, phi_6, phi_7])
        return hu_moments