import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
import shutil
import sys

from actiondatasource import ActionDataSource
from actionencoder import ActionEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import cross_validate

# Constants
DAT_X_FILENAME = "X.npy" 
DAT_Y_FILENAME = "y.npy"
DAT_META_FILENAME = "meta.npy"
DAT_LABEL_FILENAME = "class_labels.npy"
TAU_MIN_MAX = [(18,24), # boxing
                (24,35), # handclapping
                (34,45),  # handwaving
                # Try to make the jogging, running, and walking to have the same tau
                # want to see how much motion is captured 
                (16,20),  # jogging
                (16,20),  # running
                (12,16)]  # walking
INPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "input_videos")
TEMP_DIR = os.path.join(os.path.dirname(__file__), "..", "localdata")
META_DTYPE = [('key','U30'),('person_id','u8'), ('action_id','u8'), ('scene_id','u8'), ('seq_id','u8')]

# Automatically create the directory if it does not exist
if not os.path.exists(TEMP_DIR):
    os.makedirs(TEMP_DIR)

def remove_outliers(X, y, meta, threshold=1.5):
    X_inlier = None
    y_train_inlier = None
    meta_inlier = None
    for i in np.unique(y):
        # Get the indices of the class
        X_cls = X[y.flatten() == i]
        q1 = np.quantile(X_cls, 0.25, axis=0)
        q3 = np.quantile(X_cls, 0.75, axis=0)
        iqr = q3 - q1
        inlier_idx = (X_cls >= q1 - threshold * iqr).all(axis=1) & (X_cls <= q3 + threshold * iqr).all(axis=1)
        X_cls_inlier = X_cls[inlier_idx]
        y_cls_inlier = y[y.flatten() == i][inlier_idx]
        meta_cls_inlier = meta[y.flatten() == i][inlier_idx]
        if X_inlier is None:
            X_inlier = X_cls_inlier
            y_train_inlier = y_cls_inlier
            meta_inlier = meta_cls_inlier
        else:
            X_inlier = np.vstack((X_inlier, X_cls_inlier))
            y_train_inlier = np.vstack((y_train_inlier, y_cls_inlier))
            meta_inlier = np.vstack((meta_inlier, meta_cls_inlier))
    
    # Shuffle the order of the training data
    idx = np.random.permutation(X_inlier.shape[0])
    
    return X_inlier[idx], y_train_inlier[idx], meta_inlier[idx]

def generate_confusion_matrix(y_true, y_pred, class_labels, result_path):
    """
    Given the true labels and the predicted labels, this function will save the confusion matrix
    in a file. The confusion matrix will be normalized by the "true" labels.

    Also returns the accuracy of the model in percentage.

    Args:
    - y_true: np.array of shape (n_samples, 1)
    - y_pred: np.array of shape (n_samples, 1)
    - class_labels: list of strings of labels corresponding to the (numeric) classes
    - result_path: string, the path where the confusion matrix will be saved.

    Returns:
    - acc: float, the accuracy of the model (in percentage)
    - cm: np.array of shape (n_classes, n_classes), the confusion matrix
    """
    
    # Check if the dimension of the data is correct
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("The dimensions of the data are not consistent")

    cm = confusion_matrix(y_true = y_true, 
                          y_pred = y_pred,
                          normalize="true")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                  display_labels=class_labels)
    acc = np.mean(y_pred == y_true.flatten()) * 100
    
    # Save the confusion matrix display to a file
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    disp.plot()
    plt.savefig(os.path.join(result_path, "confusion_matrix_acc{:.2f}.png".format(acc)))
    
    return acc, cm

def analyze_confusion_matrix(y_true, y_pred, key_true, class_labels, metadata_path, result_path):
    """
    Given the confusion matrix, this function sorts the input metadata indicated by key_test
    based on how the model classified them. 

    The metadata will be copied in a directory with the
    following structure:

    result_path
    ├── class1
    │   ├── class1
    │   │   ├── file1
    │   │   ├── file2
    │   │   └── ...
    │   ├── class2
    │   │   ├── file1
    │   │   ├── file2
    │   │   └── ...
    
    For example, if the model classified a file with true label "boxing" as "walking", then the file
    will be copied to the directory "result_path/boxing/walking".
    
    This is useful to examine the metadata of the samples that the model classified correctly and incorrectly.
    
    Args:
    - y_true: ground truth, np.array of shape (n_samples, 1)
    - y_pred: prediction, np.array of shape (n_samples, 1)
    - key_true: np.array of shape (n_samples, 1), the metadata of the true set
    - class_labels: list of strings of labels corresponding to the (numeric) classes
    - metadata_path: string, the path where the metadata is stored
    - result_path: string, the path where the confusion matrix will be saved.    
    """
    
    # Check if the dimension of the data is correct
    if y_true.shape[0] != y_pred.shape[0] or y_true.shape[0] != key_true.shape[0]:
        raise ValueError("The dimensions of the data are not consistent")    

    # Make the result directory if it does not exist
    if not os.path.exists(result_path):
        os.makedirs(result_path)

    for i in range(len(class_labels)):
        src_path = os.path.join(metadata_path, class_labels[i])
        dst_path = os.path.join(result_path, class_labels[i])
        
        # Raise an error if the source path does not exist
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"Path {src_path} does not exist")
        
        # Remake a directory for this class
        if os.path.exists(dst_path):
            shutil.rmtree(dst_path)
        os.makedirs(dst_path)

        # Get the indices with the true label i
        y_true_idx = np.nonzero(y_true.flatten() == i)[0]
        # For each of the samples with true label i, paste the image inside a directory with the predicted label
        for j in y_true_idx:
            predicted_label = y_pred[j]
            path_j = os.path.join(dst_path, class_labels[predicted_label])
            if not os.path.exists(path_j):
                os.makedirs(path_j)
            filename = key_true[j][0]
            # Copy this file from features_path to this_class_path
            try:
                shutil.copyfile(os.path.join(src_path, filename), os.path.join(path_j, filename))
            except FileNotFoundError:
                raise FileNotFoundError(f"File {filename} not found in {src_path}")

def visualize_feature_space(X, y, class_labels):
    """This function visualizes the feature space
    
    Args:
        X (np.array): feature matrix
        y (np.array): label matrix
        class_labels (list): list of class labels
    """
    
    ##############################
    # Scale the data
    ##############################
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    fig, (ax1, ax2, ax3, ax4, ax5, ax6, ax7) = plt.subplots(7)
    for i in range(6):
        X_cls = X[y.flatten() == i]
        ax1.scatter(X_cls[:, 0], X_cls[:, 7], label=class_labels[i])
        ax2.scatter(X_cls[:, 1], X_cls[:, 8], label=class_labels[i])
        ax3.scatter(X_cls[:, 2], X_cls[:, 9], label=class_labels[i])
        ax4.scatter(X_cls[:, 3], X_cls[:, 10], label=class_labels[i])
        ax5.scatter(X_cls[:, 4], X_cls[:, 11], label=class_labels[i])
        ax6.scatter(X_cls[:, 5], X_cls[:, 12], label=class_labels[i])
        ax7.scatter(X_cls[:, 6], X_cls[:, 13], label=class_labels[i])
        
    ax1.legend()
    ax2.legend()
    ax3.legend()
    ax4.legend()
    ax5.legend()
    ax6.legend()
    ax7.legend()
    plt.show()
    
def visualize_video(data, fps=0, append_timestamp=True, im_size=(640, 480)):
    """This function loads a cv2 window and displays the video

    Caller can press 'q' to close the window

    Args:
        data (np.array): array containing the video data
    """
    cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
    wait = int(1000/fps) if fps > 0 else 0
    for i, frame in enumerate(data):
        frame = cv2.resize(src=frame, dsize=im_size, interpolation=cv2.INTER_CUBIC )
        if append_timestamp:
            cv2.putText(frame, 
                        "{}".format(i), 
                        (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.8, 
                        (255, 255, 255), 
                        1, 
                        cv2.LINE_AA)
        cv2.imshow("Video", frame)
        cv2.resizeWindow("Video", im_size[0], im_size[1])
        if cv2.waitKey(wait) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()


def collect_features(output_dir : str = "features"):
    """
    This function will collect the features from the video data 
    of data generated by the data observations in the person_id list.
    
    Args:
        output_dir (str): output directory
        
    Returns:
        None
    """

    # Define the path where the videos are stored
    output_path = os.path.join(TEMP_DIR, output_dir)
    ads = ActionDataSource(INPUT_PATH)

    # Process the features for all the videos
    BINARY_IMAGE_THRESHOLD = 15
    FILTER_WINDOW = (5, 5)
    
    # Delete the features directory and the array files
    if os.path.exists(output_path):
        shutil.rmtree(output_path)

    # Extract features from the data
    # We will form three matrices: X, y, and meta. 
    # - X will contain the features vector
    # - y will contain the labels 
    # - meta will contain the metadata (filename, person_id, action_id, scene_id)
    X = None
    y = None
    meta = None
    for i in range(ads.get_num_persons()):
        print(f"Processing person {ads.person_labels[i]}", end="")
        for j in range(ads.get_num_classes()):
            path_for_class = os.path.join(output_path, ads.class_labels[j])
            for k in range(ads.get_num_scenes()):
                print(".", end="")
                sys.stdout.flush()
                data = ads.get_data(i, j, k)
                if data is None:
                    continue
                # Loop through the cut video sequences for this person, action, and scene
                for idx_d, d in enumerate(data):
                    # For the evaluation, we will use the average tau
                    ave_tau = int((TAU_MIN_MAX[j][1] + TAU_MIN_MAX[j][0]) / 2)

                    ae = ActionEncoder(tau_min=ave_tau, tau_max=ave_tau, 
                                       binary_image_threshold=BINARY_IMAGE_THRESHOLD, 
                                       filter_window=FILTER_WINDOW)
                    for frame in d:
                        ae.process_frame(frame)
                        # Run the action encoder until half of the average tau past the middle
                        if ae.get_frame_count() == (len(d) // 2) + (ave_tau // 2):
                            mhis = ae.get_motion_history_images()
                            meis = ActionEncoder.get_motion_energy_images(mhis)
                            mhi_mei = np.concatenate((mhis[-1], meis[-1]), axis=1)
                            hu_mhi_mei = np.hstack((ActionEncoder.calculate_hu_moments(mhis)[-1], 
                                                    ActionEncoder.calculate_hu_moments(meis)[-1]))
                            break
                    x_data = hu_mhi_mei
                    filename = "{}_{}_{}_{}.png".format(ads.person_labels[i], 
                                                        ads.class_labels[j], 
                                                        ads.scene_labels[k],
                                                        idx_d)
                    meta_dat = np.array([(filename, i, j, k, idx_d)], dtype=META_DTYPE)
                    if X is None:
                        X = x_data
                        y = np.array([j])
                        meta = meta_dat
                    else:
                        X = np.vstack((X, x_data))
                        y = np.vstack((y, j))
                        meta = np.vstack((meta, meta_dat))
                    # Write the mhi and mei to a file, for each cut video sequence
                    if not os.path.exists(path_for_class):
                        os.makedirs(path_for_class)
                    cv2.imwrite(os.path.join(path_for_class, filename), mhi_mei)
        print("")

    # Save X, y, keys, and class_labels to a numpy file
    # This is to make sure that we can load the data later without reprocessing
    np.save(os.path.join(output_path, DAT_X_FILENAME), X)
    np.save(os.path.join(output_path, DAT_Y_FILENAME), y)
    np.save(os.path.join(output_path, DAT_META_FILENAME), meta)
    np.save(os.path.join(output_path, DAT_LABEL_FILENAME), np.array([label for label in ads.class_labels], dtype=np.str_))    

def load_dataset(path=None,
                 person_id : list=None,
                 action_id : list=None,
                 scene_id : list=None):
    """This function loads the dataset from the indicated path that satisfies the conditions given.

    The path should contain the following files:
    - X.npy: feature matrix
    - y.npy: label matrix
    - meta.npy: meta matrix
    - class_labels.txt: list of class labels
    
    Args:
        path (str): path to the directory containing the data
        person_id (list): list of person IDs to include
        action_id (list): list of action IDs to include
        scene_id (list): list of scene IDs to include
        
        If the list is empty, then no filtering will be done in that axis (i.e., all data will be included)

    Returns:
        Tuple: tuple containing the data
        - X: feature matrix
        - y: label matrix
        - meta: metadata matrix
        - class_labels: list of class labels
    """
    X = np.load(os.path.join(path, DAT_X_FILENAME))
    y = np.load(os.path.join(path, DAT_Y_FILENAME))
    meta = np.load(os.path.join(path, DAT_META_FILENAME))
    class_labels = np.load(os.path.join(path, DAT_LABEL_FILENAME))
    
    # Filter the data based on the person_id, action_id, and scene_id
    idx = np.ones(y.shape[0], dtype=bool)
    if person_id is not None:
        isin = np.isin(meta["person_id"], person_id).flatten()
        idx = idx & isin
    if action_id is not None:
        idx = idx & np.isin(meta["action_id"], action_id).flatten()
    if scene_id is not None:
        idx = idx & np.isin(meta["scene_id"], scene_id).flatten()

    return X[idx], y[idx], meta[idx], class_labels


def run_ml_knn(X_train, y_train, meta_train, 
               X_test, y_test, meta_test, 
               class_labels):
    """
    In this function, we want to evaluate the KNN as a model. 
    Further, we want to analyze the inaccuracy of the model with various Hu moments used.
    specifically we want to know which classes are often confused with each other.
    
    Args:
    - X_train: Feature matrix of the training data, np.array of shape (n_samples, n_features)
    - y_train: Label matrix of the training data, np.array of shape (n_samples, 1)
    - meta_train: Metadata matrix of the training data, np.array of shape (n_samples, 1)
    - X_test: Feature matrix of the testing data, np.array of shape (n_samples, n_features)
    - y_test: Label matrix of the testing data, np.array of shape (n_samples, 1)
    - meta_test: Metadata matrix of the testing data, np.array of shape (n_samples, 1)
    - class_labels: list of strings of labels corresponding to the (numeric) classes 
    
    Returns:
    - acc_pct: float, the accuracy of the model (in percentage)
    - cm: np.array of shape (n_classes, n_classes), the confusion matrix
    - model: the trained model
    - scaler: the trained scaler
    - best_hu: the best Hu moments used
    """
    
    print("=====================================")
    print("K-Nearest Neighbors")
    print("=====================================")
    
    ###############################
    ## Remove outliers from the training data using IQR
    ## Do it per class
    ###############################
    X_train, y_train, meta_train = remove_outliers(X_train, y_train, meta_train)

    ##############################
    # Extract the key_test and the groups (action_id) from the metadata
    ##############################
    groups_train = meta_train["action_id"]

    ##############################
    # Scale the data
    ##############################
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    ##############################
    # Train the model
    ##############################
    num_neighbor_range = (12, 12)
    hu_range = (4, 4)
    
    max_acc = 0
    best_neigh = None
    best_hu = None
    for num_neighbor in range(num_neighbor_range[0], num_neighbor_range[1] + 1):
        for hu_count in range(hu_range[0], hu_range[1] + 1):
            use_hu = list(range(hu_count)) + list(range(7, 7 + hu_count))

            cv = cross_validate(KNeighborsClassifier(n_neighbors=num_neighbor, n_jobs=-1, weights="distance"), 
                                X_train[:, use_hu], 
                                y_train.flatten(), 
                                cv=5, 
                                groups=groups_train, 
                                n_jobs=-1, 
                                return_estimator=True)

            test_acc = np.mean(cv["test_score"])
            estimators = cv["estimator"]

            print("#hu={}, #neigh={}...".format(hu_count, num_neighbor), end="")
            print("acc(v)= {:.2f}".format(test_acc * 100))
            
            # Get the representative model
            neigh = estimators[np.argmax(cv["test_score"])]

            if test_acc > max_acc:
                max_acc = test_acc
                best_neigh = neigh
                best_hu = use_hu   

    ##############################
    # Analyze the misclassified keys
    ##############################
    y_pred = best_neigh.predict(X_test[:, best_hu])
    result_path = os.path.join(TEMP_DIR, "results-knn_hu{}-{}".format(len(best_hu)//2, best_neigh.n_neighbors))
    acc_pct, cm = generate_confusion_matrix(y_true=y_test, 
                                            y_pred=y_pred,
                                            class_labels=class_labels, 
                                            result_path=result_path)
    print("Test Hu moments: {}".format(best_hu))
    print("Test model: {}".format(best_neigh))
    print("Test set Accuracy: {:.2f}".format(acc_pct))
    return acc_pct, cm, best_neigh, scaler, best_hu

def run_ml_rfc(X_train, y_train, meta_train, 
               X_test, y_test, meta_test, 
               class_labels):
    """
    In this function, we want to evaluate the Random Forest Classifier as a model. 
    Further, we want to analyze the inaccuracy of the model with various Hu moments used.
    specifically we want to know which classes are often confused with each other.
    
    Args:
    - X_train: Feature matrix of the training data, np.array of shape (n_samples, n_features)
    - y_train: Label matrix of the training data, np.array of shape (n_samples, 1)
    - meta_train: Metadata matrix of the training data, np.array of shape (n_samples, 1)
    - X_test: Feature matrix of the testing data, np.array of shape (n_samples, n_features)
    - y_test: Label matrix of the testing data, np.array of shape (n_samples, 1)
    - meta_test: Metadata matrix of the testing data, np.array of shape (n_samples, 1)
    - class_labels: list of strings of labels corresponding to the (numeric) classes 
    
    Returns:
    - acc_pct: float, the accuracy of the model (in percentage)
    - cm: np.array of shape (n_classes, n_classes), the confusion matrix
    - model: the trained model
    - scaler: the trained scaler
    - best_hu: the best Hu moments used
    """

    print("=====================================")
    print("Random Forest Classifier")
    print("=====================================")
    
    ##############################
    # Extract the key_test and the groups (action_id) from the metadata
    ##############################
    groups_train = meta_train["action_id"]

    ##############################
    # Scale the data
    ##############################
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    ##############################
    # Train the model
    ##############################
    depth_range = (10, 20)
    hu_range = (4, 4)
    
    max_acc = 0
    best_model = None
    best_hu = None
    
    for depth in range(depth_range[0], depth_range[1] + 1):
        for hu_count in range(hu_range[0], hu_range[1] + 1):
            use_hu = list(range(hu_count)) + list(range(7, 7 + hu_count))

            cv = cross_validate(RandomForestClassifier(n_estimators=100, max_depth=depth, n_jobs=-1),
                                X_train[:, use_hu],
                                y_train.flatten(),
                                cv=5,
                                groups=groups_train,
                                n_jobs=-1,
                                return_estimator=True)
            
            test_acc = np.mean(cv["test_score"])
            estimators = cv["estimator"]

            print("#hu={}, #depth={}...".format(hu_count, depth), end="")
            print("acc(v)= {:.2f}".format(test_acc * 100))
            
            # Get the representative model
            model = estimators[np.argmax(cv["test_score"])]
            
            if test_acc > max_acc:
                max_acc = test_acc
                best_model = model
                best_hu = use_hu   
        
    ##############################
    # Analyze the misclassified keys
    ##############################
    y_pred = best_model.predict(X_test[:, best_hu])
    result_path = os.path.join(TEMP_DIR, "results-rfc_hu{}-{}".format(len(best_hu)//2, best_model.max_depth))
    acc_pct, cm = generate_confusion_matrix(y_true=y_test, 
                                            y_pred=y_pred,
                                            class_labels=class_labels, 
                                            result_path=result_path)
    print("Test Hu moments: {}".format(best_hu))
    print("Test model: {}".format(best_model))
    print("Test set Accuracy: {:.2f}".format(acc_pct))
    return acc_pct, cm, best_model, scaler, best_hu

def run_ml_svm(X_train, y_train, meta_train, 
               X_test, y_test, meta_test, 
               class_labels):
    """
    In this function, we want to evaluate the SVM as the training model.

    Args:
    - X_train: Feature matrix of the training data, np.array of shape (n_samples, n_features)
    - y_train: Label matrix of the training data, np.array of shape (n_samples, 1)
    - meta_train: Metadata matrix of the training data, np.array of shape (n_samples, 1)
    - X_test: Feature matrix of the testing data, np.array of shape (n_samples, n_features)
    - y_test: Label matrix of the testing data, np.array of shape (n_samples, 1)
    - meta_test: Metadata matrix of the testing data, np.array of shape (n_samples, 1)
    - class_labels: list of strings of labels corresponding to the (numeric) classes 

    Returns:
    - acc_pct: float, the accuracy of the model (in percentage)
    - cm: np.array of shape (n_classes, n_classes), the confusion matrix
    - model: the trained model
    - scaler: the trained scaler
    - best_hu: the best Hu moments used
    """
    
    print("=====================================")
    print("SVM")
    print("=====================================")

    ###############################
    ## Remove outliers from the training data using IQR
    ## Do it per class
    ###############################
    X_train, y_train, meta_train = remove_outliers(X_train, y_train, meta_train)

    ##############################
    # Extract the key_test and the groups (action_id) from the metadata
    ##############################
    groups_train = meta_train["action_id"]

    ##############################
    # Scale the data
    ##############################
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    ##############################
    # Train the model
    ##############################
    hu_range = (4, 4)
    
    KERNELS = ["linear", "poly", "rbf", "sigmoid"]
    max_acc = 0
    best_svm = None
    best_hu = None
    for kernel in KERNELS:
        for hu_count in range(hu_range[0], hu_range[1] + 1):
            print(f"Using {hu_count} Hu moments...", end="")
            use_hu = list(range(hu_count)) + list(range(7, 7 + hu_count))
            
            cv = cross_validate(SVC(kernel=kernel, C=1, gamma="scale"),
                                X_train[:, use_hu],
                                y_train.flatten(),
                                cv=5,
                                groups=groups_train,
                                n_jobs=-1,
                                return_estimator=True)
            
            test_acc = np.mean(cv["test_score"])
            estimators = cv["estimator"]

            print("#hu={}, kernel={}...".format(hu_count, kernel), end="")
            print("acc(v)= {:.2f}".format(test_acc * 100))
            
            # Get the representative model
            model = estimators[np.argmax(cv["test_score"])]
                        
            if test_acc > max_acc:
                max_acc = test_acc
                best_svm = model
                best_hu = use_hu
            
    ##############################
    # Analyze the misclassified keys
    ##############################
    y_pred = best_svm.predict(X_test[:, best_hu])
    result_path = os.path.join(TEMP_DIR, "results-svm_hu{}-{}".format(len(best_hu)//2, best_svm.kernel))
    acc_pct, cm = generate_confusion_matrix(y_true=y_test, 
                                            y_pred=y_pred,
                                            class_labels=class_labels, 
                                            result_path=result_path)
    print("Test Hu moments: {}".format(best_hu))
    print("Test model: {}".format(best_svm))
    print("Test set Accuracy: {:.2f}".format(acc_pct))
    return acc_pct, cm, best_svm, scaler, best_hu

def add_null_class(X, y, meta, class_labels):
    # Add a null class to the data for each person, scene, and sequence
    ads = ActionDataSource(INPUT_PATH)
    person_ids = np.unique(meta["person_id"])
    scene_ids = np.unique(meta["scene_id"])
    seq_ids = np.unique(meta["seq_id"])

    null_action_label = "none"
    null_action_id = len(class_labels)
    class_labels_null = np.append(class_labels, null_action_label)
    X_null = X
    y_null = y
    meta_null = meta
    for person_id in person_ids:
        for scene_id in scene_ids:
            for seq_id in seq_ids:
                filename = "{}_{}_{}_{}.png".format(ads.person_labels[person_id], 
                                                    null_action_label, 
                                                    ads.scene_labels[scene_id],
                                                    seq_id)
                x = np.zeros((1, X.shape[1]))
                y = np.array([null_action_id])
                m = np.array([(filename, person_id, null_action_id, scene_id, seq_id)], dtype=META_DTYPE)

                # Append the data
                X_null = np.vstack((X_null, x))
                y_null = np.vstack((y_null, y))
                meta_null = np.vstack((meta_null, m))
                
    return X_null, y_null, meta_null, class_labels_null

def action_recognizer(video, model, scaler, hu_moments, class_labels, true_label, visualize=False, debug=False):
    """
    This function will recognize the action from the video data.
    It runs the video frame by frame, then predicts the most likely action at the specific moment.
    The most likely action is appended to the video frame.

    Args:
    - video: np.array, the video data
    - model: the trained model
    - scaler: the trained scaler
    - hu_moments: list of Hu moments used
    
    Returns:
    - video: np.array, the video data with the predicted action
    """
    
    # Process the video data
    BINARY_IMAGE_THRESHOLD = 15
    FILTER_WINDOW = (5, 5)
    
    tau_min = np.min([tau_min for tau_min, tau_max in TAU_MIN_MAX])
    tau_max = np.max([tau_max for tau_min, tau_max in TAU_MIN_MAX])
    
    # Create an encoder for each class
    video_out = None
    # Loop through the video
    ae = ActionEncoder(tau_min=tau_min, tau_max=tau_max, 
                binary_image_threshold=BINARY_IMAGE_THRESHOLD, 
                filter_window=FILTER_WINDOW)
    for i, frame in enumerate(video):
        ae.process_frame(frame)
        
        mhis = ae.get_motion_history_images()
        meis = ActionEncoder.get_motion_energy_images(mhis)
        hu_mhi = ActionEncoder.calculate_hu_moments(mhis)
        hu_mei = ActionEncoder.calculate_hu_moments(meis)
        hu_mhi_mei = np.hstack((hu_mhi, hu_mei))
        
        # Find the most common action
        if i < tau_max:
            # Default to None if frame is still smaller than tau_max
            action_id = len(class_labels) - 1
            score = 1.0
        else:
            # Make a prediction for each of the set of hu moments
            x = scaler.transform(hu_mhi_mei)
            action_ids = model.predict(x[:, hu_moments])    
            action_id = np.argmax(np.bincount(action_ids))
            score = np.mean(action_ids == action_id)
            
        if debug:
            print("Frame {}: Action: {} (Score: {:.2f})".format(i, class_labels[action_id], score * 100))
        
        # Append the action to the frame at the bottom
        appended_frame = frame.copy()

        # Make the frame twice as large, for better visualization
        appended_frame = cv2.resize(src=appended_frame, dsize=None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        
        # Add label
        cv2.putText(appended_frame, 
                    "{}".format(class_labels[action_id]), 
                    (20, appended_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    2, 
                    (255, 255, 255), 
                    2, 
                    cv2.LINE_AA)
        # Add frame number and true label on the top left
        cv2.putText(appended_frame, 
                    "{} [true:{}]".format(i, true_label), 
                    (10, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (255, 255, 255), 
                    2, 
                    cv2.LINE_AA)        
        
        # Make the appended_frame 4 dimensional
        appended_frame = np.expand_dims(appended_frame, axis=0)
        
        if video_out is None:
            video_out = appended_frame
        else:
            video_out = np.vstack((video_out, appended_frame))

        if visualize:
            cv2.imshow("Video", appended_frame)
            if cv2.waitKey(0) & 0xFF == ord('q'):
                break

    return video_out

def export_video(video, output_path, fps):
    """
    This function will export the video to a file

    Args:
    - video: np.array, the video data
    - output_path: string, the path to the output video file
    - fps: int, the frames per second of the video
    """
    
    # Write the video to a file
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (video.shape[2], video.shape[1]))
    for i in range(video.shape[0]):
        out.write(video[i])
    out.release()