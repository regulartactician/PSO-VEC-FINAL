 # PSO-VEC: Diagnosis system for Autism Spectrum Disorder using Optimized Feature Selection and Ensemble Voting

 ## Abstract:
 This research addresses the global problem of lack of accelerated and accurate diagnosis methods for Autism Spectrum Disorder (ASD), by developing a model to replace existing subjective and inefficient testing methods. This proposed model is leveraged using the Autism Brain Imaging Data Exchange (ABIDE-I) dataset, which consists of resting state functional Magnetic Resonance Imaging (fMRI) data of 1112 subjects across 17 international sites. Feature selection is performed via dual optimization techniques: F-Score to identify the brain Regions of Interest and Particle Swarm Optimization to select the optimal number of features and reduce redundancy. The selected features are classified using a Support Vector Machine which has demonstrated robust performance in the neuroimaging domain. A multi-atlas approach along with weighted ensemble voting is employed for accurate predictions, which addresses the existing time consuming, clinician variant procedures. This system achieves an accuracy of 75.27% across the entire dataset, which is better compare to other state of art algorithms. The integration of these methodologies enables the system to identify critical neuro-markers which can help in early diagnosis of ASD, thus representing an important step towards reliable diagnostic tools in the future.

 ### Environment Setup
      python -m pip install -r requirements.txt

 We use the [ABIDE I Preprocessed dataset](https://fcon_1000.projects.nitrc.org/indi/abide/) for the research work.

### Run Experiments

##### 1.Run download_abide.py to download the preprocessed data.
    python download_abide.py rois_aal rois_cc200 rois_ez --pipeline cpac --strategy filt_global 

##### 2.Run prepare_data.py to compute the correlation.Then we get hdf5 file.
    python prepare_data.py 

##### 3.Run fscore.py to select the features using ANOVA F-Score values
    python fscore.py 

##### 4.Run pso.py to select the top features from previously selected features using Particle Swarm Optimization
    python pso.py

##### 5.Run svm.py to train and test the model
    python svm.py

