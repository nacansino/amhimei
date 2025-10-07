import cv2
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import core
from actiondatasource import ActionDataSource
from actionencoder import ActionEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

INPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "input_videos")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output_images")

##----------------------------------------------------------------------------------------------------------------------
def prepare_action_data():
    features_path = os.path.join(os.path.dirname(__file__), "..", "localdata", "features")
    if not os.path.exists(features_path):
        os.makedirs(features_path)  
    core.collect_features(features_path)
##----------------------------------------------------------------------------------------------------------------------
def expt_1_thresholding():
    ads = ActionDataSource(INPUT_DIR)

    # Get a sample video data (person01, action=walking, scene=d1, first sequence)
    video = ads.get_data(0, 4, 0)[0]
    
    threshold = [1, 10, 50, 100]

    for t in threshold:
        ae = core.ActionEncoder(tau_min=34, tau_max=52,binary_image_threshold=t)
        for i in range(len(video)//2):
            ae.process_frame(video[i])
            bmi = ae.get_binary_motion_signal()
            frame = cv2.cvtColor(video[i], cv2.COLOR_BGR2GRAY)
        cv2.imwrite(os.path.join(OUTPUT_DIR, "expt1_bmi_thr{}.png".format(t)), bmi)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "expt1_frame.png"), frame)
##----------------------------------------------------------------------------------------------------------------------
def expt_2_preprocessing():
    ads = ActionDataSource(INPUT_DIR)

    # Get a sample video data (person04, action=handwaving, scene=d1, first sequence)
    video = ads.get_data(3, 2, 0)[0]

    # (filter_on, morph_on)
    setting = [(False, False),
                (True, False),
                (False, True),
                (True, True)]
    binary_image_threshold = 3

    last_frame = cv2.cvtColor(video[len(video)//2 - 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    curr_frame = cv2.cvtColor(video[len(video)//2], cv2.COLOR_BGR2GRAY).astype(np.float32)

    display = None
    text = ["thresholding only", "+filter only", "+morph only", "both filter&morph"]

    for i, s in enumerate(setting):
        frame_t_1 = last_frame
        frame_t = curr_frame

        if s[0]:
            # Filter the frames first to remove unwanted motion
            frame_t_1 = cv2.GaussianBlur(frame_t_1, (5, 5), 0)
            frame_t = cv2.GaussianBlur(frame_t, (5, 5), 0)

        # Get the difference between the two frames
        bmi = np.where((frame_t - frame_t_1) >= binary_image_threshold, 1, 0).astype(np.float32)

        if s[1]:
            # Do an Opening (erosion followed by dilation) to remove salt-and-pepper noise
            kernel = np.ones((2, 2), np.uint8)
            bmi = cv2.morphologyEx(bmi, cv2.MORPH_OPEN, kernel).astype(np.uint8)

        bmi = (bmi * 255).astype(np.uint8)
        
        # Add a white border to the bmi
        bmi = cv2.copyMakeBorder(bmi, 3, 20, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        
        # Make the bmi a 3-channel image
        bmi = cv2.cvtColor(bmi, cv2.COLOR_GRAY2BGR)
        
        # Add a text label to the bmi on the bottom
        cv2.putText(bmi, 
                    text[i], 
                    (5, bmi.shape[0] - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    (255, 0, 0),
                    2)
        
        if display is None:
            display = bmi
        else:
            display = np.hstack((display, bmi))

    # Stack the frame to the left of the display
    curr_frame = cv2.copyMakeBorder(video[len(video)//2], 3, 20, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    display = np.hstack((curr_frame, display))

    cv2.imwrite(os.path.join(OUTPUT_DIR, "expt2_frame-thr-kernel-erosion.png"), display)
##----------------------------------------------------------------------------------------------------------------------
def expt_3_temporal_features():
    ads = ActionDataSource(INPUT_DIR)

    # Get a sample video data for each class
    display = None
    for action_id in range(ads.get_num_classes()):
        # Use person11, scene d4, first sequence
        video = ads.get_data(10, action_id, 2)[0]

        # Compute the temporal features
        ae = ActionEncoder(tau_min=core.TAU_MIN_MAX[action_id][0], 
                                tau_max=core.TAU_MIN_MAX[action_id][1])
        # Process until past the middle of the video
        for i in range((len(video)//2) + (core.TAU_MIN_MAX[action_id][1]//2) - 1):
            ae.process_frame(video[i])
        mhi = ae.get_motion_history_images()
        mei = ActionEncoder.get_motion_energy_images(mhi)
        mhi = mhi[-1]
        mei = mei[-1]
        frame = cv2.cvtColor(video[len(video)//2], cv2.COLOR_BGR2GRAY)
        
        # Add a white border to the mhi, mei, and frame
        mhi = cv2.copyMakeBorder(mhi, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        mei = cv2.copyMakeBorder(mei, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        frame = cv2.copyMakeBorder(frame, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        
        # Add a text label to the frame on its top-left corner
        label = ads.class_labels[action_id]
        cv2.putText(frame, label, (5, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        row = np.hstack((frame, mhi, mei))
        if display is None:
            display = row
        else:
            display = np.vstack((display, row))        

    # Reshape the display to fit the screen
    display = np.hstack((display[:display.shape[0]//2, :], display[display.shape[0]//2:, :]))

    cv2.imwrite(os.path.join(OUTPUT_DIR, "expt3_frame-mhi-mei.png"), display)
##----------------------------------------------------------------------------------------------------------------------
def expt_4_trimming():
    ads = ActionDataSource(INPUT_DIR)

    # Get a sample video data (person22, action=handwaving, scene=d3, first sequence)
    action_id = 2
    video = ads.get_data(22, action_id, 0)[0]

    # Compute the temporal features
    ae = ActionEncoder(tau_min=core.TAU_MIN_MAX[action_id][0], 
                       tau_max=core.TAU_MIN_MAX[action_id][1])
    # Process until past the middle of the video
    
    video_frames = None
    for i in range(len(video)):
        ae.process_frame(video[i])
        
        # Get a frame every 15 frames
        if (i % 15) == 0:
            frame = cv2.copyMakeBorder(video[i], 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            # Add a text label to the frame on its top-left corner
            label = "{}".format(i)
            cv2.putText(frame, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            if video_frames is None:
                video_frames = frame
            else:
                video_frames = np.hstack((video_frames, frame))
                
        # If it's in the middle, extract the mhi
        if i == (len(video)//2) - 1:
            mhi = ae.get_motion_history_images()[-1]
            mhi = cv2.cvtColor(mhi, cv2.COLOR_GRAY2BGR)
            mhi = cv2.copyMakeBorder(mhi, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.imwrite(os.path.join(OUTPUT_DIR, "expt4_mhi-frame{}.png".format(i)), mhi)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "expt4_video_frames.png"), video_frames)
##----------------------------------------------------------------------------------------------------------------------
def expt_5_hu_moments():
    """
    In this experiment, we will explore the effect of 
    adjusting the number of Hu moments used as features.
    """
    
    # Explore the effect of using different number of Hu moments
    # First 7: only MHI, of increasing number of Hu moments
    # Next 7: only MEI, of increasing number of Hu moments
    # Last 7: both MHI and MEI, of increasing number of Hu moments
    hu_moments = \
        [[j for j in range(i)] for i in range(1, 8)] + \
        [[j+7 for j in range(i)] for i in range(1, 8)] + \
        [[j for j in range(i)]+[j+7 for j in range(i)] for i in range(1,8)]
    
    features_path = os.path.join(os.path.dirname(__file__), "..", "localdata", "features")

    ##############################
    # Load the data
    ##############################
    features_path = os.path.join(os.path.dirname(__file__), "..", "localdata", "features")
    X_train, y_train, meta_train, _ = core.load_dataset(path=features_path,
                                                     person_id=[10, 11, 12, 13, 14, 15, 16, 17, 21, 1, 2, 4, 18, 19, 20, 22])
    X_val, y_val, _, _ = core.load_dataset(path=features_path,
                                            person_id=[23, 24, 0, 4])
    X_test, y_test, _, _ = core.load_dataset(path=features_path,
                                               person_id=[5, 6, 7, 8, 9])

    ##############################
    # Remove outliers from the training data using IQR
    # Do it per class
    ##############################
    X_train, y_train, meta_train = core.remove_outliers(X_train, y_train, meta_train)
    
    ##############################
    # Scale the data
    ##############################
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    ##############################
    # Train the model using different number of Hu moments
    ##############################
    num_neighbor = 12 # fix this for the experiment
 
    max_acc = 0
    best_neigh = None
    best_hu = None
    accuracies = np.zeros(len(hu_moments))
    for i, use_hu in enumerate(hu_moments):

        X_train_hu = X_train[:, use_hu]
        X_val_hu = X_val[:, use_hu]

        neigh = KNeighborsClassifier(n_neighbors=num_neighbor, n_jobs=-1, weights="distance")
        neigh.fit(X_train_hu, y_train.reshape(-1))

        # Compute the accuracy
        train_acc = neigh.score(X_train_hu, y_train)
        val_acc = neigh.score(X_val_hu, y_val)

        print("hu={}, #neigh={}...".format(use_hu, num_neighbor), end="")
        print("acc(t, v)= {:.2f} | {:.2f}".format(train_acc * 100, val_acc * 100))
        
        accuracies[i] = val_acc
        
        if val_acc > max_acc:
            max_acc = val_acc
            best_neigh = neigh
            best_hu = use_hu   

    ##############################
    # Analyze
    ##############################
    # Get the score on a test set
    test_acc = best_neigh.score(X_test[:, best_hu], y_test)
    print("Hu moments with highest accuracy: {}".format(best_hu))
    print("Best accuracy: {:.2f}".format(test_acc * 100))

    ##############################
    # Make a bar plot for each groups
    ##############################
    lbl = ["hu:{}".format(i) for i in range(1, 8)]
    titles = ["MHI", "MEI", "MHI and MEI"]
    for j in range(3):
        hm = hu_moments[j*7:(j+1)*7]
        acc = accuracies[j*7:(j+1)*7]
        # Vary the color for each Hu moment
        colors = plt.cm.viridis(np.linspace(0, 1, 7))
        plt.figure(figsize=(10, 8))
        plt.bar(np.arange(len(hm)), acc * 100, color=colors)
        plt.xlabel("Number of Hu Moments", fontsize=16)
        plt.ylabel("Accuracy", fontsize=16)
        plt.title("Using {}".format(titles[j]), fontsize=20)
        plt.ylim([45, 85]) # adjust y-axis limits
        plt.xticks(np.arange(len(hm)), labels=lbl, rotation=45)    
        # Make the text bigger
        plt.tick_params(axis='both', which='major', labelsize=20)
        plt.tight_layout()
        # Annotate 
        for i, v in enumerate(acc):
            text = "{:.2f}".format(v * 100.0)
            plt.text(i, v * 100 + 1, text, ha="center", va="bottom", fontsize=20)
        
        # Save the plot to a file
        plt.savefig(os.path.join(OUTPUT_DIR, "expt5_hu_moments-{}.png".format(titles[j])))
        
    # Write the accuracies to a file
    with open(os.path.join(OUTPUT_DIR, "expt5_accuracies.txt"), "w") as f:
        for i, acc in enumerate(accuracies):
            f.write("{:.2f}\n".format(acc))
##----------------------------------------------------------------------------------------------------------------------
def expt_6_model_selection():
    """
    In this experiment, we will explore the effect of 
    adjusting the number of neighbors used in the KNN model.
    """
    
    features_path = os.path.join(core.TEMP_DIR, "features")

    ##############################
    # Load the data
    ##############################
    # Randomly select 20 persons for training (for use in both training and validation), 
    # and 5 persons for testing
    # We set the seed to 0 to ensure reproducibility
    np.random.seed(0)
    person_idx = np.arange(25)
    np.random.shuffle(person_idx)    
    X_train, y_train, meta_train, class_labels = core.load_dataset(path=features_path,
                                                     person_id=person_idx[:20])
    X_test, y_test, meta_test, _ = core.load_dataset(path=features_path,
                                               person_id=person_idx[20:25])

    ##############################
    # Run the model training and evaluation
    ##############################
    model_names = ["knn", "rfc", "svm"]
    acc = dict()
    cm = dict()
    model = dict()
    acc["knn"], cm["knn"], model["knn"], knn_scaler, knn_hu = core.run_ml_knn(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                                                X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                                                class_labels=class_labels)
    acc["rfc"], cm["rfc"], model["rfc"], _, _= core.run_ml_rfc(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                                              X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                                              class_labels=class_labels)
    acc["svm"], cm["svm"], model["svm"], _, _ = core.run_ml_svm(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                                               X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                                               class_labels=class_labels)
    
    # Create a combined confusion matrix with just one colorbar, for each confusion matrix
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for i, model_name in enumerate(model_names):
        disp = ConfusionMatrixDisplay(cm[model_name], display_labels=class_labels)
        disp.plot(ax=ax[i], xticks_rotation=45)
        title = "{} (acc={:.2f})".format(model_name, acc[model_name])
        ax[i].set_title(title, fontsize=16)
        # Remove the axes labels and colorbar for each subplot
        ax[i].set_ylabel("")
        ax[i].set_xlabel("")
        ax[i].set_yticks([])
        ax[i].set_xticklabels(ax[i].get_xticklabels(), fontsize=12)
        ax[i].images[-1].colorbar.remove()
    # Add back the common labels, ticks, and colorbar
    fig.colorbar(disp.im_, ax=ax)
    ax[0].set_ylabel("True Label", fontsize=12)
    ax[1].set_xlabel("Predicted Label", fontsize=12)
    ax[0].set_yticks(np.arange(len(class_labels)))
    ax[0].set_yticklabels(class_labels, fontsize=12)
    plt.savefig(os.path.join(OUTPUT_DIR, "expt6_confusion_matrix.png"))
    plt.subplots_adjust(bottom=0.1)
    
    # Just for the KNN, run the analyzer to get the drill-down of images of correct and incorrect predictions
    y_pred_knn = model["knn"].predict(knn_scaler.transform(X_test)[:, knn_hu])
    result_path = os.path.join(core.TEMP_DIR, 
                               "results-knn_hu{}-{}".format(len(knn_hu)//2, model["knn"].n_neighbors))
    core.analyze_confusion_matrix(y_true=y_test,
                                  y_pred=y_pred_knn,
                                  key_true=meta_test["key"],
                                  class_labels=class_labels,
                                  metadata_path=os.path.join(core.TEMP_DIR, "features"),
                                  result_path=result_path)

##----------------------------------------------------------------------------------------------------------------------

def expt_7_classification_per_scene():
    """
    The performance of the classifier is evaluated for each scene
    """
    features_path = os.path.join(core.TEMP_DIR, "features")

    ##############################
    # Load the data
    ##############################
    # Randomly select 20 persons for training (for use in both training and validation), 
    # and 5 persons for testing
    # We set the seed to 0 to ensure reproducibility
    np.random.seed(0)
    person_idx = np.arange(25)
    np.random.shuffle(person_idx)    
    X_train, y_train, meta_train, class_labels = core.load_dataset(path=features_path,
                                                     person_id=person_idx[:20])
    X_test, y_test, meta_test, _ = core.load_dataset(path=features_path,
                                               person_id=person_idx[20:25])

    ##############################
    # Run the model training
    ##############################
    model = dict()
    scaler = dict()
    _, _, model["knn"], scaler["knn"], _ = core.run_ml_knn(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                                       X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                                       class_labels=class_labels)
    _, _, model["rfc"], scaler["rfc"], _= core.run_ml_rfc(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                            X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                            class_labels=class_labels)
    _, _, model["svm"], scaler["svm"], _ = core.run_ml_svm(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                            X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                            class_labels=class_labels)
    
    ##############################
    # Evaluate the model per scene
    ##############################
    # For this, fix the number of Hu moments to 4
    feature_idx = list(range(4)) + list(range(7, 7 + 4))
    scene_labels = ["homogenous", "scale variation", "different clothes", "lighting variation"]
    accuracies = dict()
    for model_name in model.keys():
        acc_per_model = dict()
        for scene_id, scene in enumerate(scene_labels):
            # Get the data for the scene
            sceneids = meta_test["scene_id"].flatten()
            select_scenes_idx = np.argwhere(sceneids == scene_id).flatten()
            # Scale the data
            X_test_scene = scaler[model_name].transform(X_test[select_scenes_idx])
            X_test_scene = X_test_scene[:, feature_idx]
            y_test_scene = y_test[select_scenes_idx]
            
            # Get the accuracy
            acc = model[model_name].score(X_test_scene, y_test_scene)
            acc_per_model[scene] = acc
        accuracies[model_name] = acc_per_model

    ##############################
    # Create a line plot showing the accuracy per scene, for each model
    ##############################
    plt.figure(figsize=(10, 8))
    plt.set_cmap("viridis")
    # add markers for each scene
    markers = ["o", "s", "D", "^"]
    for i, model_name in enumerate(model.keys()):
        acc_per_model = accuracies[model_name]
        plt.plot(scene_labels, [acc_per_model[scene] for scene in scene_labels], label=model_name, marker=markers[i])
    plt.xlabel("Scene")
    plt.ylabel("Accuracy")
    plt.title("Accuracy per Scene")
    plt.ylim([0.4, 1])
    plt.xticks(rotation=45)
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "expt7_accuracy_per_scene_line.png"))
##----------------------------------------------------------------------------------------------------------------------
def expt8_null_class():
    """
    In this experiment, we will explore the effect of adding a null class to the dataset.
    """
    
    features_path = os.path.join(core.TEMP_DIR, "features")

    ##############################
    # Load the data
    ##############################
    # Randomly select 20 persons for training (for use in both training and validation), 
    # and 5 persons for testing
    # We set the seed to 0 to ensure reproducibility
    np.random.seed(0)
    person_idx = np.arange(25)
    np.random.shuffle(person_idx)    
    X_train, y_train, meta_train, class_labels = core.load_dataset(path=features_path,
                                                     person_id=person_idx[:20])
    X_test, y_test, meta_test, _ = core.load_dataset(path=features_path,
                                               person_id=person_idx[20:25])
    
    # Add a null class to the dataset, proportionate to the number of samples in the other classes
    X_train, y_train, meta_train, class_labels_train = core.add_null_class(X_train, y_train, meta_train, class_labels)
    X_test, y_test, meta_test, class_labels_test = core.add_null_class(X_test, y_test, meta_test, class_labels)

    class_labels = class_labels_train
    ##############################
    # Run the model training and evaluation
    ##############################
    model_names = ["knn", "rfc", "svm"]
    acc = dict()
    cm = dict()
    model = dict()
    acc["knn"], cm["knn"], model["knn"], _, _ = core.run_ml_knn(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                                                X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                                                class_labels=class_labels)
    acc["rfc"], cm["rfc"], model["rfc"], _, _= core.run_ml_rfc(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                                              X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                                              class_labels=class_labels)
    acc["svm"], cm["svm"], model["svm"], _, _ = core.run_ml_svm(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                                               X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                                               class_labels=class_labels)

    # Create a combined confusion matrix with just one colorbar, for each confusion matrix
    fig, ax = plt.subplots(1, 3, figsize=(20, 7))
    for i, model_name in enumerate(model_names):
        disp = ConfusionMatrixDisplay(cm[model_name], display_labels=class_labels)
        disp.plot(ax=ax[i], xticks_rotation=45)
        ax[i].set_title(model_name)
        # Remove the axes labels and colorbar for each subplot
        ax[i].set_ylabel("")
        ax[i].set_xlabel("")
        ax[i].set_yticks([])
        ax[i].images[-1].colorbar.remove()
    # Add back the common labels, ticks, and colorbar
    fig.colorbar(disp.im_, ax=ax)
    ax[0].set_ylabel("True Label")
    ax[1].set_xlabel("Predicted Label")
    ax[0].set_yticks(np.arange(len(class_labels)))
    ax[0].set_yticklabels(class_labels)
    plt.savefig(os.path.join(OUTPUT_DIR, "expt8_null-class-confusion-matrix.png"))
##----------------------------------------------------------------------------------------------------------------------
def expt9_test_video():
    """
    For this experiment, we will use a KNN classifier  to classify a test video as it plays.
    """
    features_path = os.path.join(core.TEMP_DIR, "features")

    ##############################
    # Load the data
    ##############################
    # Randomly select 20 persons for training (for use in both training and validation), 
    # We set the seed to 0 to ensure reproducibility
    np.random.seed(0)
    person_idx = np.arange(25)
    np.random.shuffle(person_idx)
    X_train, y_train, meta_train, class_labels = core.load_dataset(path=features_path,
                                                                   person_id=person_idx[:20])
    X_test, y_test, meta_test, _ = core.load_dataset(path=features_path,
                                                     person_id=person_idx[20:25])
    # Add a null class to the dataset, proportionate to the number of samples in the other classes
    X_train, y_train, meta_train, class_labels_train = core.add_null_class(X_train, y_train, meta_train, class_labels)
    X_test, y_test, meta_test, class_labels_test = core.add_null_class(X_test, y_test, meta_test, class_labels)

    class_labels = class_labels_train
    ##############################
    # Train the model
    ##############################
    _, _, model, scaler, best_hu = core.run_ml_rfc(X_train=X_train, y_train=y_train, meta_train=meta_train,
                                                   X_test=X_test, y_test=y_test, meta_test=meta_test, 
                                                   class_labels=class_labels)


    # Get a sample video data for each class
    # Select a person that is not in the training set
    ads = ActionDataSource(INPUT_DIR)
    snapshot_locations = [0.0, 0.25, 0.5, 0.75, 1.0]
    
    long_video = None
    for i in range(ads.get_num_classes()):
        sample_video = ads.get_data(personID=person_idx[-1], actionID=i, sceneID=3)
        if sample_video is not None:
            sample_video = sample_video[0]
            video_out = core.action_recognizer(sample_video, 
                                               model, 
                                               scaler, 
                                               best_hu, 
                                               class_labels, 
                                               ads.class_labels[i],
                                               visualize=False,
                                               debug=False)
        # Save snapshots of the video per class
        snapshot = None
        for snap in snapshot_locations:
            frame = video_out[np.clip(int(len(video_out) * snap), 0, len(video_out) - 1)]
            # add a white border to the frame
            frame = cv2.copyMakeBorder(frame, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            if snapshot is None:
                snapshot = frame
            else:
                snapshot = np.hstack((snapshot, frame))
        # Stack the videos
        if long_video is None:
            long_video = video_out
        else:
            long_video = np.vstack((long_video, video_out))
        # Export the snapshots
        cv2.imwrite(os.path.join(OUTPUT_DIR, "expt9_snaps-{}.png".format(ads.class_labels[i])), snapshot)
    # Export the combined videos
    core.export_video(long_video, os.path.join(OUTPUT_DIR, "expt9_video.avi"), fps=25)
##----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    # Create the output directory if it does not exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Run the experiments
    prepare_action_data()
    expt_1_thresholding()
    expt_2_preprocessing()
    expt_3_temporal_features()
    expt_4_trimming()
    expt_5_hu_moments()
    expt_6_model_selection()
    expt_7_classification_per_scene()
    expt8_null_class()
    expt9_test_video()

    pass