import numpy as np
import cv2
import os

class ActionDataSource:
    """This class represents a data source for the action recognition dataset:
    
    https://web.archive.org/web/20190901190223/http://www.nada.kth.se/cvap/actions/
    
    Args:
        path (str): path to the data source directory. 
        This directory should contain the sequence information file, as well as the video files
        organized in subdirectories
    """

    SEQ_INFO_FILENAME = "00sequence.csv"

    @staticmethod
    def parse_sequence_info(path, filename = SEQ_INFO_FILENAME):
        """Parse the sequence information
        
        Args:
            path (str): path to the local data directory
            filename (str): name of the sequence information file
            
        Returns:
            dict: dictionary containing the sequence information
        """
        data = {}
        with open(os.path.join(path, filename), "r") as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                # Ignore comments
                if line.startswith("#"):
                    continue
                # Split the line by comma. The first element is the ID, the rest are sequence ranges
                parts = line.split(",")
                id = parts[0].strip()
                # Parse each sequence range into list of tuples, then save to data
                # so it would be easier to access later
                data[id] = [tuple(map(int, x.split("-"))) for x in parts[1:]]    
        return data
    
    @staticmethod
    def parse_person_class_scene_labels_from_filenames(filenames : list):
        """Parse the class and scene labels from the filenames
        
        Args:
            filenames (list): list of filenames
            
        Returns:
            Tuple: tuple containing the class and scene labels
            - class_labels: list containing the class labels
            - scene_labels: list containing the scene labels
        """
        person_labels = dict()
        class_labels = dict()
        scene_labels = dict()
        for filename in filenames:
            parts = filename.split("_")
            person_label = parts[0].lower().strip()
            class_label = parts[1].lower().strip()
            scene_label = parts[2].lower().strip()
            person_labels[person_label] = True
            class_labels[class_label] = True
            scene_labels[scene_label] = True

        return (list(person_labels.keys()), list(class_labels.keys()), list(scene_labels.keys()))

    def __init__(self, path):
        self.path = path
        self.sequence_info = self.parse_sequence_info(path)
        self.person_labels, self.class_labels, self.scene_labels = \
            self.parse_person_class_scene_labels_from_filenames(list(self.sequence_info.keys()))
        pass
    
    def get_num_persons(self):
        """Get the number of persons
        
        Returns:
            int: number of persons
        """
        return len(self.person_labels)
    
    def get_num_classes(self):
        """Get the number of classes
        
        Returns:
            int: number of classes
        """
        return len(self.class_labels)
    
    def get_num_scenes(self):
        """Get the number of scenes
        
        Returns:
            int: number of scenes
        """
        return len(self.scene_labels)

    def get_data(self, personID : int, actionID : int, sceneID : int):
        """Get the video data
        
        Args:
            personID (str): person ID (indexed from 0)
            actionID (str): action ID (indexed from 0)
            sceneID (str): scene ID (indexed from 0)
            
        Returns:
            list: List of video sequences
        """
        if personID < 0 or personID >= len(self.person_labels):
            raise ValueError("Invalid person ID")
        if sceneID < 0 or sceneID >= len(self.scene_labels):
            raise ValueError("Invalid scene ID")
        if actionID < 0 or actionID >= len(self.class_labels):
            raise ValueError("Invalid action ID")
        person = self.person_labels[personID]
        scene = self.scene_labels[sceneID]
        action = self.class_labels[actionID]
        data_name = "{}_{}_{}".format(person, action, scene)
        data_filename = data_name + "_uncomp.avi"
        
        # Check if the data exists
        if data_name not in self.sequence_info:
            return None

        # Load the video data using openCV, then return a numpy array
        video_path = os.path.join(self.path, action, data_filename)
        cap = cv2.VideoCapture(video_path)
        data = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            data.append(frame)
        cap.release()
        
        # Then, cut the video to the sequence ranges
        sequence_ranges = self.sequence_info[data_name]
        sequence_data = []
        for start, end in sequence_ranges:
            sequence_data.append(np.array(data[start:end]))
        return sequence_data
