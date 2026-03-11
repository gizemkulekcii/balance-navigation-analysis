'''
This script processes postuography data files, converting them from space-seperated text files to CSV format.
It also prepares the data for further analysis by segmenting it into different conditions and calculating relevant metrics
for postural sway and balance control.

The conditions are as follows:
1. Trial 1: Eyes Open (EO), stable surface
2. Trial 2: Eyes closed(EC), stable surface
3. Trial 3: Eyes open (EO), head tilted
4. Trial 4: Eyes closed (EC), head tilted
5. Trial 5: Eyes open (EO), foam surface
6. Trial 6: Eyes closed (EC), foam surface
7. One Leg Stand (right)
8. One Leg Stand (left)

- Eyes Open (EO) and Eyes Closed (EC) conditions to evaluate the contribution of visual input to balance control.
- Head tilted to assess the impact of vestibular inputs on postural control
- Foam surface to challenge stability and assess the ability to maintain balance under unstable conditions.
- One-leg stand tests to evaluate static balance and lower limb stability.

Manually delete or clean the existing files (*.csv) and *.png plots before rerunning the code to avoid overwriting issues.

Folder should be folllow the this structure Postuography - Pre, Post - subjects

pathLength(cm): Total Displacement (DOT) - Euclidean distance traveled by the Center of Pressure (CoP) during the assessment.
pathLength_AP / ML use Manhattan (axis-wise) distance
pathLength ≠ pathLength_AP + pathLength_ML

Postural sway is mostly < 2 Hz.

FFT = For postural sway, windowing is standard.

'''
import os
import re
import csv
import pandas as pd
import numpy as np
import pymc as pm
import arviz as az
import pytensor
from scipy.stats import pearsonr
from scipy.stats import chi2
import statsmodels.api as sm

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import plotly.express as px
from plotly.subplots import make_subplots

import scipy.stats as stats
from scipy.stats import chi2
from scipy.signal import butter, filtfilt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LinearRegression

from tabulate import tabulate
import textwrap


def noExtensiontoCSV(file_path, subdir_path, file):
    '''
    The function reads the space-separated text file, splits each line into columns, and writes them to the CSV file. 
    Output CSV file is saved in the specified subdirectory with the same name as the input file but with a .csv extension
    '''
    # Define the output CSV file path
    output_file = os.path.join(subdir_path, f'{file}.csv')

    # Define headers for the CSV file
    header =['Time(ms)', 'Force 1(kg)', 'Force 2(kg)','Force 3(kg)', 'Force 4(kg)', 'CoP_x(cm)', 'CoP_y(cm)', 'Total Force(kg)']
                    
    # Convert the space-separated text file to a CSV file
    with open(file_path, 'r')as in_file:
        lines = in_file.readlines()
        with open(output_file,'w', newline='') as out_file:
            writer = csv.writer(out_file)
            if header:
                writer.writerow(header)
            for line in lines:
                row = line.strip().split()
                writer.writerow(row)
        
        # Save the output file
        print(f'Converted {file_path} to {output_file}')

def dataSegmentation(df, file, output_path):
    
    # Define the conditions based on the file name
    conditions = {
        'trial1.csv': 'EO_stable',
        'trial2.csv' : 'EC_stable',
        'trial3.csv': 'EO_headTilted' ,
        'trial4.csv': 'EC_headTilted',
        'trial5.csv': 'EO_foam',
        'trial6.csv' : 'EC_foam'
    }

    condition = None # Initialize the condition variable
    
    # Determine the condition based on the file name
    for key, value in conditions.items():

        # Check if the key is in the file name (case-insensitive)
        if key in file.lower():
            condition = value
            print(f'Condition for {file} is {condition}')
            break

    if condition is None:
        raise ValueError(f'Unknown condition for file: {file}')
    
    # Add a new column for the condition
    df['Condition'] = condition 
        
    # Save the updated DataFrame 
    df.to_csv(output_path, index=False)

def butter_lowpass_filter(data, cutoff, fs, order):
    '''
    Apply a Butterwoth low-pass filter to the data.
    '''
    nyquist = 0.5 * fs # Nyquist frequency 
    normal_cutoff = cutoff / nyquist
    
    # Get the filter coefficients
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data) # Apply the filter to the data
    return y

def plot_filtered_CoP(time, original_data, filtered_data, label, condition, subject, output_dir):
    '''
    Plot the original and filtered data.
    '''
    plt.figure(figsize=(12, 6))
    plt.plot(time, original_data, label= f'Raw {label}', alpha=0.5)
    plt.plot(time, filtered_data, label=f'Filtered {label}', linewidth=2)
    plt.xlabel('Time(s)')
    plt.ylabel(label)
    plt.title(f'Low-pass Filtering of {label} for {subject}, Condition: {condition}')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.show()
    
    # Create the folder path for the images
    folder_path = os.path.join(output_dir, 'Filtered vs Raw CoP(cm) Data')
    os.makedirs(folder_path, exist_ok=True)

    filename = f'{label}_for_{subject}_{condition}.png'
    file_path = os.path.join(folder_path, filename)
    plt.savefig(file_path)
    plt.close()

    print(f'Plot saved for {subject}')

def filter(df, file, output_path, subject_id, subdir_path):
    
    #======= CoP Outlier Removal ==============
    # Detect invalid CoPs before filtering
    maxCoP = 20  # threshold in cm
    badCoP = (df['CoP_x(cm)'].abs() > maxCoP) | (df['CoP_y(cm)'].abs() > maxCoP) # Detect invalid CoPs
    df.loc[badCoP, ['CoP_x(cm)', 'CoP_y(cm)']] = np.nan # Remove invalid CoPs - set to NaN

    bad_ratio = badCoP.mean()
    print(f"{bad_ratio*100:.2f} % of CoP samples marked as invalid")

    if bad_ratio > 0.05:  # >5%
        raise ValueError(f"Too many invalid CoP samples ({bad_ratio*100:.1f}%) in {file}")

    #========= Time normalization and sorting =========
    # Convert time from milliseconds to seconds and normalize to start from 0
    df['Time(s)'] = df['Time(ms)'] / 1000.0
    # Sort by time to ensure correct temporal order
    df = df.sort_values('Time(s)').reset_index(drop=True)
    # Normalize time to start at zero
    df['Time(s)'] = df['Time(s)'] - df['Time(s)'].min() # Adjust time to start from 0
    
    # Calculate total duration in seconds
    duration = df['Time(s)'].iloc[-1]
    df['Duration(s)'] = duration
    print(f'Duration for {file} is {duration:.2f} seconds')
  
    #============ Trimming =============
    # Trim the first and last 10 seconds 
    if "Time(s)" in df.columns: 
        start_time = 10
        end_time = df["Time(s)"].max() - 10
        df= df[(df["Time(s)"] >= start_time) & (df["Time(s)"] <= end_time)].copy()
            
        # Normalize time again and recalculate duration
        df['Time(s)'] = df['Time(s)'] - df['Time(s)'].min()
        duration = df['Time(s)'].iloc[-1]
        df['Duration(s)'] = duration
        print(f'New duration for {file} is {duration:.2f} seconds')
                       
    # Compute the sampling rate from average time difference
    sampling_interval = np.mean(np.diff(df['Time(s)'])) # dT, the time duration btw two consecutive samples
    sampling_rate = 1 / sampling_interval # in Hertz(Hz) or Samples per second
    df['sampling_rate'] = sampling_rate
    print(f'Sampling rate for {file} is {sampling_rate:.2f} Hz')       

    #======= Interpolation ==============
    max_gap = int(0.5 * sampling_rate) # max 0.5 secs
    for col in ['CoP_x(cm)', 'CoP_y(cm)']:
        df[col] = df[col].interpolate(
            method='linear',
            limit = max_gap,
            limit_direction='both'
        )          

    remaining_nans = df[['CoP_x(cm)', 'CoP_y(cm)']].isna().mean().mean()
    if remaining_nans > 0:
        raise ValueError("Uninterpolated NaNs remain — trial should be discarded")
 
    #============ Filter =============
    # Define filter parameters
    cutoff_freq = 2.5 # Cutoff frequency in Hz
    order = 2

    # Apply low-pass filter to CoP signals
    df['fCoP_x(cm)'] = butter_lowpass_filter(df['CoP_x(cm)'], cutoff_freq, sampling_rate, order)
    df['fCoP_y(cm)'] = butter_lowpass_filter(df['CoP_y(cm)'], cutoff_freq, sampling_rate, order)

    # Plot the original CoP data vs filtered CoP data and save
    plot_filtered_CoP(df['Time(s)'], df['CoP_x(cm)'], df['fCoP_x(cm)'], 'CoP_AP(cm)', df['Condition'].iloc[0], subject_id, subdir_path)
    plot_filtered_CoP(df['Time(s)'], df['CoP_y(cm)'], df['fCoP_y(cm)'], 'CoP_ML(cm)', df['Condition'].iloc[0], subject_id, subdir_path)            

    # Save the pdated DataFrame 
    df.to_csv(output_path, index=False)
    print(f'Filtered data saved to {output_path}')

def computeMetrics(df, assessment_dir, subject_id):
    print('============ COMPUTE METRICS  =============')

    # Convert df to numpy array
    CoP_ML = df['fCoP_x(cm)'].to_numpy()
    CoP_AP = df['fCoP_y(cm)'].to_numpy()
    
    # Duration
    df = df.sort_values('Time(s)').reset_index(drop=True)
    duration = df['Time(s)'].iloc[-1] - df['Time(s)'].iloc[0]
    
    # --------------------------------------------------
    # ------ Time Domain Distance Measures -------------
    # --------------------------------------------------
    mean_AP = np.mean(CoP_AP) # Mean Distance AP
    mean_ML = np.mean(CoP_ML) # Mean Distance ML

    # Resultant Distance (RD) centered on the mean CoP
    rd = np.sqrt(
        (CoP_AP - mean_AP)**2 + (CoP_ML - mean_ML)**2
    )

    mean_rd = np.mean(rd) # Mean Distance

    # ----------------------- RMS (Root Mean Square) Distance -------------------------------
    # Compute RMS (Root Mean Square) of the resultant distance of CoP from its mean position
    rms = np.sqrt(np.mean(rd**2))
    rms_ap = np.sqrt(np.mean((CoP_AP - mean_AP)**2))
    rms_ml = np.sqrt(np.mean((CoP_ML - mean_ML)**2))

    # ------------------------ Mean Velocity --------------------------

    sampling_interval = np.mean(np.diff(df['Time(s)'])) # dT, the time duration btw two consecutive samples
    fs = 1 / sampling_interval

    # Frame to frame displacement - displacement btw consecutive samples
    d_AP = np.diff(CoP_AP)
    d_ML = np.diff(CoP_ML)

    # Resultant path length (2D)
    path = np.sum(np.sqrt(d_ML**2 + d_AP**2))
    # Directional Path Lengths
    path_AP = np.sum(np.abs(d_AP))
    path_ML = np.sum(np.abs(d_ML))

    meanVel = path / (len(CoP_AP) * sampling_interval)
    meanVel_AP = path_AP / (len(CoP_AP) * sampling_interval)
    meanVel_ML = path_ML / (len(CoP_AP) * sampling_interval)
    print(f'Duration = {duration} seconds and len(CoP_AP) * sampling_interval = {(len(CoP_AP) * sampling_interval)} seconds ')

    # -------------------------------------------------------
    # ---------------- Time-Domain Area Measures ------------
    # -------------------------------------------------------
    
    # Calculate the elliptical area 95% (EA) containing 95% of the CoP
    points = np.column_stack((CoP_ML, CoP_AP)) # Create 2D array 
    points = points[~np.isnan(points).any(axis=1)] # Remove NaNs
        
    # Compute covariance matrix and eigenvalues
    cov_matrix = np.cov(points, rowvar=False)
    eigenvalues, _ = np.linalg.eigh(cov_matrix)
    eigenvalues = np.sort(eigenvalues)[::-1]
    
    chi_square_val = 5.991  
    ea = np.pi *  chi_square_val * np.sqrt(eigenvalues[0] * eigenvalues[1])

    metrics_dict = {
        'RMS(cm)': rms,
        'RMS_AP(cm)': rms_ap,
        'RMS_ML(cm)': rms_ml,
        'meanVel(cm/s)': meanVel,
        'meanVel_AP(cm/s)': meanVel_AP,
        'meanVel_ML(cm/s)': meanVel_ML,
        'EA(cm2)': ea
    }

    # Create a metrics file if it does not exist, or append to it if it does
    metrics_file_path = os.path.join(assessment_dir, 'metrics.csv')

    write_header = not os.path.exists(metrics_file_path) or os.path.getsize(metrics_file_path) == 0

    with open(metrics_file_path, 'a', newline='') as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow([
                'Subject', 'Condition',
                'RMS(cm)', 'RMS_AP(cm)', 'RMS_ML(cm)',
                'meanVel(cm/s)', 'meanVel_AP(cm/s)', 'meanVel_ML(cm/s)',
                'EA(cm2)'
            ])

        writer.writerow([
            subject_id,
            df['Condition'].iloc[0],
            rms, rms_ap, rms_ml,
            meanVel, meanVel_AP, meanVel_ML,
            ea
        ])

    metrics_df = pd.DataFrame([metrics_dict])
    metrics_df['Subject'] = subject_id
    metrics_df['Condition'] = df['Condition'].iloc[0]

def plotMovement(df, subject_id, assessment, subdir_path):
    print('============ PLOT MOVEMENT Function =============')
    # CoP coordinates
    CoP_x = df['fCoP_x(cm)'].to_numpy()
    CoP_y = df['fCoP_y(cm)'].to_numpy()
    CoP_data = np.column_stack((CoP_x, CoP_y))

    # Ellipse parameters (95% confidence)
    cov = np.cov(CoP_data, rowvar=False)
    mean = np.mean(CoP_data, axis=0)
    eigenvals, eigenvecs = np.linalg.eigh(cov)
    order = eigenvals.argsort()[::-1]
    eigenvals, eigenvecs = eigenvals[order], eigenvecs[:, order]
    angle = np.degrees(np.arctan2(*eigenvecs[:, 0][::-1]))
    chi_square_val = chi2.ppf(0.95, df=2)  # 95% confidence ellipse
    width, height = 2 * np.sqrt(eigenvals * chi_square_val)

    # Create ellipse object for checking points outside
    inv_cov = np.linalg.inv(cov)
    centered = CoP_data - mean
    mahal_sq = np.sum(centered @ inv_cov * centered, axis=1)
    is_outside = mahal_sq > chi_square_val
    out_times = df['Time(s)'][is_outside].to_numpy()

    # Plot the CoP movement in a scatter plot
    plt.figure(figsize=(10, 10))
    plt.scatter(CoP_x, CoP_y, c=df['Time(s)'], cmap='viridis', alpha=0.5)
    plt.colorbar(label='Time(s)')
    plt.xlabel('CoP_x(cm)')
    plt.ylabel('CoP_y(cm)')
    plt.title(f'CoP Movement for {subject_id} in {assessment}, Condition: {df["Condition"][0]}')
    plt.grid(True)
    plt.axis('equal')

    ellipse = Ellipse(xy=mean, width=width, height=height, angle=angle,
                      edgecolor='red', fc='None', lw=2, linestyle='--', label='95% Ellipse')
    plt.gca().add_patch(ellipse)
    plt.legend()
    plt.tight_layout()
    
    # Create the folder path for the images
    folder_path = os.path.join(subdir_path, 'Sway')
    os.makedirs(folder_path, exist_ok=True)
    filename = f'Sway_for_{subject_id}_{assessment}_{df["Condition"][0]}.png'
    file_path = os.path.join(folder_path, filename)
    plt.savefig(file_path)
    plt.close()
    print(f'Sway plot saved for {subject_id} in {assessment}, Condition : {df["Condition"][0]}')

def reshapeCSV(df, root_dir):
    metrics = df.columns.tolist()
    
    # Remove 'Subject', 'Assesment Type' and 'Condition' from the metrics list
    # This assumes that these columns are not part of the metrics to be reshaped
    metrics = [metric for metric in metrics if metric not in ['Subject', 'Condition']]

    # Pivot the table to have subjects as rows and metrics as columns
    #df_reshaped = df.pivot(index='Subject', columns='Condition', values=metrics)
    df_reshaped = df.pivot_table(
    index='Subject',
    columns='Condition',
    values=metrics,
    aggfunc='mean'   # or median
    )

    # Flatten the MultiIndex columns
    df_reshaped.columns = [f"{metric}_{condition}" for metric, condition in df_reshaped.columns]
    # Reset the index to make 'Subject' a column again
    df_reshaped.reset_index(inplace=True)

    # Save the reshaped DataFrame to a new CSV file
    df_reshaped.to_csv(f'{root_dir}/rmetrics.csv', index=False)
    print(f'Reshaped data saved to {root_dir}/rmetrics.csv')
    return df_reshaped

def summaryMetrics(df, metrics, root_dir):
    # Define the condition pairs to compare
    conditions = ["EO_stable", "EC_stable", "EO_headTilted", "EC_headTilted", "EO_foam", "EC_foam"]
    
    results = []
    for metric in metrics:
        # Add error bars (mean ± standard deviation)
        for i, cond in enumerate(conditions):
            cond_data = df[df['Condition'] == cond][metric]
            mean_val = cond_data.mean()
            std_val = cond_data.std()
            
            
            # Save results from both dataframes
            results.append({
                'Metric': metric,
                'Condition': cond,
                'Dataset': 'df',
                'Mean': mean_val,
                'Std': std_val
            })
           
    # Create DataFrame from results
    results_df = pd.DataFrame(results)

    # Save to CSV
    results_df.to_csv(f'{root_dir}/metrics_summary.csv', index=False)
    return results_df

def compareConditions(df, metrics, root_dir):
    
    # Multicollinearity Check
    corr = df[metrics].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm')
    plt.title("Correlation between sway metrics")
    plt.show()

    p_pairs = [("EO_stable", "EC_stable"), ("EO_headTilted", "EC_headTilted"), ("EO_foam", "EC_foam")]
    p_conditions = ["EO_stable", "EC_stable", "EO_headTilted", "EC_headTilted", "EO_foam", "EC_foam"]
    p_df = df[df['Condition'].isin(p_conditions)]

    EO_conditions = ['EO_stable', 'EO_headTilted', 'EO_foam']
    EC_conditions = ['EC_stable', 'EC_headTilted', 'EC_foam']

    EO_df = df[df['Condition'].isin(EO_conditions)]
    EC_df = df[df['Condition'].isin(EC_conditions)]
    
    for metric in metrics:

        plot_p(metric, p_df, p_conditions, p_pairs, root_dir)
        plot(metric, EO_df, EO_conditions, root_dir, 'EO')
        plot(metric, EC_df, EC_conditions, root_dir, 'EC')
    
def plot_p(metric, p_df, p_conditions, p_pairs, root_dir):
    plt.figure(figsize=(8, 5))
    ax = sns.boxplot(x='Condition', y=metric, data=p_df, order=p_conditions, palette='pastel')
    sns.stripplot(x='Condition', y=metric, data=p_df,order=p_conditions, color='gray', alpha=0.5, jitter=True)
        
    # Add error bars (mean ± standard deviation)
    for i, cond in enumerate(p_conditions):
        cond_data = p_df[p_df['Condition'] == cond][metric]
        mean_val = cond_data.mean()
        std_val = cond_data.std()
        ax.errorbar(i, mean_val, yerr=std_val, fmt='o', color='black', capsize=5)

    # Paired t-tests and p-value display
    for pair in p_pairs:
        cond1, cond2 = pair
        data1 = p_df[p_df['Condition'] == cond1]
        data2 = p_df[p_df['Condition'] == cond2]

        # Match on Subject for paired test
        merged = pd.merge(data1, data2, on='Subject', suffixes=(f'_{cond1}', f'_{cond2}'))
            
        if len(merged) > 0:
            stat, pval = stats.ttest_rel(merged[f'{metric}_{cond1}'], merged[f'{metric}_{cond2}'])

            # Plot the annotation line
            x1 = p_conditions.index(cond1)
            x2 = p_conditions.index(cond2)
            y_max = max(p_df[metric].max(), data1[metric].max(), data2[metric].max())
            y, h = y_max * 1.05, y_max * 0.02
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c='k')
                
            # Annotate with p-value
            annotation = f"p = {pval:.3f}" if pval >= 0.001 else "p < 0.001"
            ax.text((x1 + x2) * 0.5, y + h + h * 0.2, annotation, ha='center', va='bottom', color='k')

    plt.title(f'{metric} Across Conditions (All Subjects)')
    plt.ylabel(metric)
    plt.xlabel('Condition')
    plt.xticks(rotation=20)
    plt.tight_layout()

    # Create the folder path for the images
    folder_path = os.path.join(root_dir, 'Comparison')
    os.makedirs(folder_path, exist_ok=True)
    metric = metric.replace("/", "_").replace(" ", "_")
    filename = f'{metric}_for_p_comparison.png'
    file_path = os.path.join(folder_path, filename)
    plt.savefig(file_path)

    #plt.show()
    plt.close()

def plot(metric, df, conditions, root_dir,  label):
    plt.figure(figsize=(8, 5))
    ax = sns.boxplot(x='Condition', y=metric, data=df, order=conditions, palette='Set2')
    sns.stripplot(x='Condition', y=metric, data=df, order=conditions, color='gray', alpha=0.5, jitter=True)

    # Error bars
    for i, cond in enumerate(conditions):
        cond_data = df[df['Condition'] == cond][metric]
        mean_val = cond_data.mean()
        std_val = cond_data.std()
        ax.errorbar(i, mean_val, yerr=std_val, fmt='o', color='black', capsize=5)


    # Dynamically find baseline
    baseline = next((c for c in conditions if 'stable' in c.lower()), None)

    # Pairwise comparisons to baseline
    if baseline:
        for other_cond in conditions:
            if other_cond == baseline:
                continue

            data1 = df[df['Condition'] == baseline]
            data2 = df[df['Condition'] == other_cond]

            merged = pd.merge(data1, data2, on='Subject', suffixes=(f'_{baseline}', f'_{other_cond}'))

            if len(merged) > 0:
                stat, pval = stats.ttest_rel(merged[f'{metric}_{baseline}'], merged[f'{metric}_{other_cond}'])

                x1 = conditions.index(baseline)
                x2 = conditions.index(other_cond)
                y_max = max(data1[metric].max(), data2[metric].max())
                y, h = y_max * 1.05, y_max * 0.02
                ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c='k')

                annotation = f"p = {pval:.3f}" if pval >= 0.001 else "p < 0.001"
                ax.text((x1 + x2) * 0.5, y + h * 1.2, annotation, ha='center', va='bottom', color='k')
    else:
        print(f" No 'stable' condition found in: {conditions}. Skipping t-tests.")

    plt.title(f'{metric} for {label} conditions')
    plt.ylabel(metric)
    plt.xlabel('Condition')
    plt.xticks(rotation=20)
    plt.tight_layout()

    folder_path = os.path.join(root_dir, 'Comparison')
    os.makedirs(folder_path, exist_ok=True)
    metric_clean = metric.replace("/", "_").replace(" ", "_")
    file_path = os.path.join(folder_path, f'{metric_clean}_{label}_condition_comparison.png')
    plt.savefig(file_path)
    #plt.show()
    plt.close()

def plot_pca_loadings(pca, feature_names, top_n, pcs): 
    n_pcs = len(pcs)

    fig = make_subplots(
        rows=n_pcs,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[f"PC{pc + 1}" for pc in pcs],
        vertical_spacing=0.08
    )
    
    for i, pc in enumerate(pcs, start=1):
        loadings = pd.Series(pca.components_[pc], index=feature_names)
        top_features = loadings.abs().sort_values(ascending=False).head(top_n).index

        plot_data = (
            loadings[top_features]
            .sort_values()
            .reset_index()
        )
        plot_data.columns = ["Feature", "Loading"]

        fig.add_bar(
            x=plot_data["Loading"],
            y=plot_data["Feature"],
            orientation="h",
            row=i,
            col=1,
            showlegend=False
        )

        # Vertical zero line per subplot
        fig.add_vline(
            x=0,
            line_width=1,
            line_dash="dash",
            line_color="black",
            row=i,
            col=1
        )

    # Global layout
    fig.update_layout(
        height=350 * n_pcs,
        width=900,
        title_text="Top Feature Loadings Across Principal Components",
        template="simple_white",
        font=dict(size=14),
        margin=dict(l=160, r=40, t=80, b=40)
    )

    fig.update_xaxes(title_text="Loading Weight")

    fig.show()

def plot_ev(explained_var):
    #Plot explained variance 
    plt.figure(figsize=(8, 5))
    plt.bar(range(1, len(explained_var) + 1), explained_var * 100, alpha=0.7, align='center')
    plt.step(range(1, len(explained_var) + 1), np.cumsum(explained_var) * 100, where='mid', label='Cumulative Explained Variance')
    plt.plot(len(explained_var), np.cumsum(explained_var)[-1] * 100, 'ro') # add cumulative line and value at the last point
    plt.text(len(explained_var), np.cumsum(explained_var)[-1] * 100, f'{np.cumsum(explained_var)[-1] * 100:.1f}%', fontsize=10, va='bottom', ha='right')
    plt.xlabel('Principal Component')
    plt.ylabel('Percentage of Explained Variance (%)')
    plt.title('PCA Explained Variance')
    plt.xticks(range(1, len(explained_var) + 1))
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.show()

def runCCA(df, x_col, y_col, cond, n_permutations=5000, random_state=42, make_plots=False):

    df = df[x_col + y_col].dropna()
    
    # Standardize the features
    X = StandardScaler().fit_transform(df[x_col].values)
    Y = StandardScaler().fit_transform(df[y_col].values)
    
    n_samples = X.shape[0]
    n_comp = min(len(x_col), len(y_col))
   
    # Fit CCA model
    cca = CCA(n_components=n_comp, scale=True)
    cca.fit(X, Y)

    # Transform X and Y to canonical variables
    X_c, Y_c = cca.transform(X, Y)

    # Compute canonical correlations for each component
    canonical_corr = np.array([
        np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1]
        for i in range(n_comp)
    ])

    print(f"\nCanonical Correlations for condition: {cond}")
    for i, r in enumerate(canonical_corr, start=1):
        print(f"CC{i}: r = {r:.3f}")

    # Compute canonical loadings (Correlations with variates)
    x_loadings_df, y_loadings_df = computeCanonicalLoadings(
        X, Y, X_c, Y_c, x_col, y_col
    )

    if make_plots:

        # Canonical correlations bar plot
        plt.figure(figsize=(5,4))
        plt.bar([f"CC{i+1}" for i in range(n_comp)],
                canonical_corr, color='lightgrey', edgecolor='k')
        plt.ylabel("Canonical Correlation")
        plt.title(f"Canonical Correlations ({cond})")
        plt.tight_layout()
        plt.show()

        # Canonical Score Plots
        for i in range(n_comp):
            plt.figure()
            plt.scatter(X_c[:, i], Y_c[:, i])
            plt.xlabel(f"X_c{i+1}")
            plt.ylabel(f"Y_c{i+1}")
            plt.title(f"Canonical Variates CC{i+1} ({cond})")
            plt.show()

        # Canonical Loadings  - which variables influence their canonical variates the most
    
        for label, df_load in zip(
            ["X", "Y"], [x_loadings_df, y_loadings_df]
        ):
            plt.figure(figsize=(8, 4))
            sns.heatmap(
                df_load,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                annot_kws={"size": 7}
            )
            plt.title(f"Canonical loadings ({label}) – {cond}")
            plt.tight_layout()
            plt.show()

            #print(f"\nCanonical Loadings for {label} variables ({cond}):" )
            #print(df_load)
    # ----------------
    # Permutation Test
    # ---------------
    rng = np.random.default_rng(random_state)
    perm_corrs = np.zeros((n_permutations, n_comp))

    for p in range(n_permutations):
        Y_perm = rng.permutation(Y)

        cca_p = CCA(n_components=n_comp, scale=True)
        cca_p.fit(X, Y_perm)
        Xp, Yp = cca_p.transform(X, Y_perm)

        for i in range(n_comp):
            perm_corrs[p, i] = np.corrcoef(Xp[:, i], Yp[:, i])[0, 1]
    
    obs_corrs = np.abs(canonical_corr)
    perm_corrs = np.abs(perm_corrs)

    perm_pvals = np.array([
        (np.sum(perm_corrs[:, i] >= obs_corrs[i]) + 1) / (n_permutations + 1)
        for i in range(n_comp)
    ])
    
    #print(f"Permutation Test Results for {cond}: ")
    #for i in range(n_comp):
    #    print(f"CC{i+1}: r = {obs_corrs[i]:.3f}, p = {perm_pvals[i]:.4f}")
    
    # Return results as a dictionary
    return {
        "X_scores": X_c,
        "Y_scores": Y_c,
        "canonical_corr": canonical_corr,
        "p_values": perm_pvals,
        "x_loadings": x_loadings_df,
        "y_loadings": y_loadings_df,
        "n_samples": n_samples
    }

def computeCanonicalLoadings(X, Y, X_c, Y_c, x_col, y_col):
    # Compute canonical loadings as correlation coefficients btw original variables and their canonical variates
    
    # X loadings
    x_loadings = np.zeros((X.shape[1], X_c.shape[1])) # of original X variables x # of canonical components for X
    for i in range(X.shape[1]):
        for j in range(X_c.shape[1]):
            x_loadings[i, j] = np.corrcoef(X[:, i], X_c[:, j])[0, 1]
    
    # Create DataFrame for X loadings
    x_loadings_df = pd.DataFrame(x_loadings, 
                                index=x_col, 
                                columns=[f"CC{j+1}" for j in range(X_c.shape[1])])
    
    # Y loadings
    y_loadings = np.zeros((Y.shape[1], Y_c.shape[1] )) # of original Y variables x # of canonical components for Y
    for i in range(Y.shape[1]):
        for j in range( Y_c.shape[1]):
            y_loadings[i, j] = np.corrcoef(Y[:, i], Y_c[:, j])[0, 1]
    
    # Create DataFrame for Y loadings
    y_loadings_df = pd.DataFrame(y_loadings,
                                index=y_col,
                                columns=[f"CC{j+1}" for j in range(Y_c.shape[1])])

    return x_loadings_df, y_loadings_df

def residualize(df, cols, covariate_col):
    """
    Residualize multiple columns with respect to a single covariate (e.g., Age)
    """
    X = df[[covariate_col]].values  # shape (n_samples, 1)

    resid_df = pd.DataFrame(index=df.index) # DataFrame to hold residuals with same rows as df

    for col in cols:
        y = df[col].values
        # Fit OLS model
        model = sm.OLS(y, sm.add_constant(X)).fit()
        residuals = model.resid # Calculate residuals
        #print(f'Residualizing {col} with respect to {covariate_col}: R^2 = {model.rsquared:.4f}')
        resid_df[col] = residuals

    return resid_df

def load_and_prepare_tests_data():
    # --------------------------------------
    # Load and Prepare Tests Data
    # --------------------------------------
    spatial_anxiety_path = 'Postuography/pre-assessment/SpatialAnxiety-Digital.csv'
    vss_path = 'Postuography/pre-assessment/VSS-Digital.csv'
    fes_path = 'Postuography/pre-assessment/FES-Digital.csv'
    dhi_path = 'Postuography/pre-assessment/DHI-G-Digital.csv'
    elbe_df = 'Postuography/pre-assessment/overview_intervention-2.csv'
    
    spatial_anxiety_df = pd.read_csv(spatial_anxiety_path)
    vss_df = pd.read_csv(vss_path)
    fes_df = pd.read_csv(fes_path)
    dhi_df = pd.read_csv(dhi_path)
    elbe_df = pd.read_csv(elbe_df)
    
    # Spatial Anxiety Scale(SAS) Scores
    spatial_anxiety_df = spatial_anxiety_df[['Subject', 'SAS_Score']].dropna()
    elbe_spatial_anxiety_df = elbe_df[['Subject', 'SAS_Score']].dropna()
    spatial_anxiety_df = pd.concat([spatial_anxiety_df, elbe_spatial_anxiety_df])
    
    # VSS(Vertigo-Symptom Scale) Scores
    vss_df = vss_df[['Subject', 'VSS_Score']].dropna()
    elbe_vss_df = elbe_df[['Subject', 'VSS_Score']].dropna()
    vss_df = pd.concat([vss_df, elbe_vss_df])

    # FES-I(Falls Efficacy Scale) Scores
    fes_df = fes_df[['Subject', 'FES_Score']].dropna()
    elbe_fes_df = elbe_df[['Subject', 'FES_Score']].dropna()
    fes_df = pd.concat([fes_df, elbe_fes_df])
    
    # DHI(Dizziness Handicap Inventory) Scores
    dhi_df = dhi_df[['Subject', 'DHI_Score']].dropna(subset=['DHI_Score'])
    elbe_dhi_df = elbe_df[['Subject', 'DHI_Score']].dropna(subset=['DHI_Score'])
    dhi_df = pd.concat([dhi_df, elbe_dhi_df])

    return spatial_anxiety_df, vss_df, fes_df, dhi_df

def wilksLambdaTest(canonical_corrs, n_samples, p, q):
    """
    Classical Wilks' Lambda test for CCA (Bartlett approximation)
    """
    s = min(p, q)
    r = np.array(canonical_corrs[:s])

    # Wilks' lambda
    wilks_lambda = np.prod(1 - r**2) 
    wilks_lambda = np.clip(wilks_lambda, 1e-12, 1) # Avoid log(0)

    # Bartlett's chi-square approximation
    chi2_stat = -( n_samples - 1 - (p + q + 1) / 2) * np.log(wilks_lambda)

    df = p * q # degrees of freedom
    p_value = chi2.sf(chi2_stat, df)

    #print("Wilks' Lambda Test Results:")
    #print(f"Wilks' Lambda: {wilks_lambda:.4f} ")
    #print(f"Chi-square Statistic: {chi2_stat:.4f}")
    #print(f"Degrees of Freedom: {df}")
    #print(f"P-value: {p_value:.4f}")

    return wilks_lambda, chi2_stat, df, p_value

def swayRatios(metrics_df, sway_metrics, sway_conditions, root_dir):

    # Set Seaborn theme for all plots
    sns.set_theme(style="whitegrid", context="paper")
    
    # Set global font and size for all plots
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize':10,
        'xtick.labelsize':8,
        'ytick.labelsize':8,
        'legend.fontsize':8,
        'figure.titlesize':12
    })

    metrics_df = metrics_df.copy()
    plot_conditions = [cond for cond in sway_conditions if cond != 'EO_stable']
    
    n = len(sway_metrics)
    m = len(plot_conditions)
    fig, axes = plt.subplots(n, m, figsize=(3.2*m, 2.8*n), squeeze=False)
    panel_letter = ord('A')  # Start with 'A'
    
    for i, metric in enumerate(sway_metrics):
        baseline_col = f'{metric}_EO_stable'
        for j, condition in enumerate(plot_conditions):
            ax = axes[i, j]

            # Create column names for the condition, ratio and log ratio
            condition_col = f'{metric}_{condition}'
            ratio_col = f'{metric}_ratio_{condition}'
            log_ratio_col = f'log_{metric}_ratio_{condition}'
                
            # Calculate the ratio and log ratio of the metric for the condition compared to the baseline
            eps = 1e-6 # small constant to avoid division by zero
            ratio = metrics_df[condition_col]/ (metrics_df[baseline_col] + eps)  # Calculate ratio of the metric 
            metrics_df[ratio_col] = ratio  # Add the ratio to the df

            log_ratio = np.log(metrics_df[ratio_col]) # Calculate log ratio of the metric
            metrics_df[log_ratio_col] = log_ratio # Add the log ratio to the df

            df_plot = metrics_df[[ratio_col, log_ratio_col]].replace([np.inf, -np.inf], np.nan).dropna() # Drop rows with inf or NaN values
            
            if len(df_plot)<5:
                ax.set_visible(False)
                continue
        
            #print(f'Ratio for {condition} = {metrics_df[ratio_col]}')
            #print(f'Log Ratio for {condition} = {metrics_df[log_ratio_col]}')
        
            # Plot density plot for the ratios
            sns.kdeplot(df_plot[ratio_col], fill=True, lw=1, alpha=0.35, color='black',label='Ratio', ax=ax)
            sns.kdeplot(df_plot[log_ratio_col], fill=True, lw=1, alpha=0.35, color='gray',linestyle='--', label='Log Ratio', ax=ax)
            ax.text(-0.18,1.05, chr(panel_letter), transform=ax.transAxes, fontsize=11, fontweight='bold', va='top')
            panel_letter += 1
            ax.set_title(f'{metric}/{condition}', pad=2)
            ax.set_xlabel('Value')
            ax.set_ylabel('Density')
            ax.legend(frameon=False, fontsize=7)
    fig.suptitle('Density Plots of Sway Metric Ratios and Log Ratios', y=1.02)
    fig.tight_layout()
    
    save_path = os.path.join(root_dir, 'sway_metric_ratios_density_plots.png')
    fig.savefig(save_path, dpi=600, bbox_inches='tight')
    
    plt.show()
    plt.close(fig)

    # Save the updated metrics dataframe
    metrics_df_path = os.path.join(root_dir,'metrics_ratio.csv')
    metrics_df.to_csv(metrics_df_path, index=False)
    #print(f'Updated metrics with ratios saved to {metrics_df_path}')
    
    return metrics_df

def stars(p):
        if p < 0.001:
            return '***'
        elif p < 0.01:
            return '**'
        elif p < 0.05:
            return '*'
        else:
            return ''  

def saveTablePNG(df, filename):
    
    # Wrap long column names
    wrapped_cols = ['\n'.join(textwrap.wrap(col,15)) for col in df.columns]
    df_display = df.copy()
    df_display.columns = wrapped_cols

    n_rows, n_cols = df_display.shape

    # Dynamic figure size based on the number of rows and columns
    fig_width = max(8, n_cols * 1.6)
    fig_height = max(2, n_rows * 0.45 + 1)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')

    table = ax.table(
        cellText=df_display.round(3).values,
        colLabels=df_display.columns,
        cellLoc='center',
        loc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=600, bbox_inches='tight') 
    plt.close() 

def main():
    root_dir = 'Postuography/pre'
    
    # Check if the root directory exits
    if not os.path.exists(root_dir):
        print(f'Root directory {root_dir} does not exist.')
        return
    print(f'Processing root directory: {root_dir}')
    
    flag = False #!!! Set to True to run the whole pipeline, set to False if you already have the metrics.csv file
    if flag == True:     
        # Iterate through each subdirectory (which are subjects) in the root directory
        for subdir in os.listdir(root_dir):

            # Skip the .DS_Store file if it exists
            if subdir == ".DS_Store":
                continue  # Skip macOS metadata file

            print(f'Processing subject: {subdir}')
            subdir_path = os.path.join(root_dir, subdir)

            # Check if the path is a directory
            if os.path.isdir(subdir_path): 
                    
                # Iterate through each file in the subdirectory
                for file in os.listdir(subdir_path):
                    
                    # If you have already converted space-separated text files to csv files, you can skip the files without an extension and process only the csv files.
                    #!!! UNCOMMENT the following line if you already convert space-seperated text files to csv files
                    if file == ".DS_Store" or not os.path.splitext(file)[1]: # Skip the .DS_Store file and files without an extension
                        continue  # Skip macOS metadata file and files without and extension
                        
                    #!!! UNCOMMENT the following lines if you don't have ANY CSV FILES in the subdirectory
                    #if file == ".DS_Store": # Skip the .DS_Store file if it exists
                    #   continue  
                        
                    file_path = os.path.join(subdir_path, file)
                    print(f'File path: {file_path}')
                        
                    # Check if the path is a csv file
                    if os.path.isfile(file_path) and file_path.lower().endswith('.csv'):
                        print(f'Processing: {file}')
                            
                        # Read the CSV file into a DataFrame 
                        df = pd.read_csv(file_path, sep=None, engine='python')
                            
                        # Check if the DataFrame is empty
                        if df.empty:
                            print(f'Warning: {file} is empty. Skipping...')
                            continue

                        # Extract the subject id from the folder name (e.g., sub-001_1 -> sub-001), if no underscore, take the full folder name
                        subject_id = subdir.split('_')[0] 

                        # Create a new folder for the updated CSV files
                        csv_folder_name = 'Updated CSV Files' 
                        csv_folder_path = os.path.join(subdir_path, csv_folder_name) 
                        os.makedirs(csv_folder_path, exist_ok=True)
                            
                        # Create the full file path for the updated CSV file
                        updated_file_name = file.replace(".csv", "_.csv") # Create a new file name for the updated CSV file
                        updated_file_path = os.path.join(csv_folder_path, updated_file_name)

                        # Data Segmentation into conditions 
                        dataSegmentation(df, file, updated_file_path)

                        # Filter the data to remove noise and artifacts
                        # The signals were lowpass filtered with 2nd order Butterworth filter and cut-off frequency of 5 Hz.
                        filter(df, file, updated_file_path, subject_id, subdir_path)
                        
                        # Read the updated CSV file into a DataFrame
                        updated_df = pd.read_csv(updated_file_path)

                        # Calculate Metrics for the filtered data
                        computeMetrics(updated_df, root_dir, subject_id)
                        
                        # Visualize the movement on the postural sway
                        #plotMovement(updated_df, subject_id, 'pre', subdir_path)
                    else:
                        print(f'Skipping {file} as it is not a valid CSV file.')
                        # If the file is not a CSV file, check if it has no extension and process it as a space-separated text file
                        print(f'Checking if {file} is a space-separated text file.')
                        # !!! If you ADD NEW SUBDIRECTORIES, run this pipeline for them SEPERATELY to convert space-seperated text files to csv files first
                        if os.path.isfile(file_path) and not os.path.splitext(file)[1]:
                            print(f'Processing {file} as a space-separated text file.')
                            noExtensiontoCSV(file_path, subdir_path, file) # Convert space-separated text file to CSV
                        else: # If the file is not a valid file or does not have a .csv extension 
                            print(f'Skipping {file} as it is not a valid file or does not have a .csv extension.')
                    print(f'Finished processing {file} in {subdir_path} \n')    
                print(f'Finished processing subdirectory: {subdir}\n')
        print(f'Finished processing root directory: {root_dir}')
    
    metrics_df_path = os.path.join(root_dir,'metrics.csv')
    metrics_df = pd.read_csv(metrics_df_path)
    sway_metrics =  ['meanVel_ML(cm/s)', 'meanVel_AP(cm/s)', 'RMS_ML(cm)', 'RMS_AP(cm)','EA(cm2)']
    sway_conditions = ['EO_stable', 'EC_stable', 'EO_headTilted','EC_headTilted', 'EO_foam', 'EC_foam']

    # Compare Conditions
    #compareConditions(metrics_df, sway_metrics, root_dir)
    # Summary metrics
    #metrics_summary_df = summaryMetrics(metrics_df, sway_metrics, root_dir)

    # Reshape Metrics DataFrame
    reshaped_df = reshapeCSV(metrics_df, root_dir)

    # Filter DataFrame to include only rows with complete data for selected sway metrics
    pattern = '|'.join([re.escape(metric) for metric in sway_metrics]) # Create a regex pattern to match any of the metric names as substrings    
    sway_columns = [col for col in reshaped_df.columns if re.search(pattern, col)] # Filter columns that match the pattern
    sway_df = reshaped_df.dropna(subset=sway_columns).copy() # Drop rows with missing data in selected metrics

    # Sway metrics into Ratios using baseline condition (EO_stable)
    sway_ratio_df = swayRatios(sway_df, sway_metrics, sway_conditions, root_dir)
    #metrics_ratio_df = sway_ratio_df.filter(regex='_ratio') # Extract only the ratio columns for CCA
    #metrics_ratio_df.insert(0, 'Subject', sway_df['Subject'])

    # --------------------------------------
    # Load and Prepare PI Data
    # --------------------------------------
    pi_file_path = 'pi_all.csv'
    pi_df = pd.read_csv(pi_file_path)
    pi_metrics = ['PIerror', 'PIangleerrorabs']
    
    # --------------------------------------
    # Load and Prepare Age and Sex Data
    # --------------------------------------
    demographics_path = 'Postuography/info.xlsx'
    demographics_df = pd.read_excel(demographics_path)
    demographics_df = demographics_df[['Subject', 'Age']]
    
    # --------------------
    # Merge Data Frames
    # --------------------
    merged_df = pd.merge(sway_ratio_df, pi_df, on='Subject', how='inner')
    merged_df =  pd.merge(merged_df, demographics_df, on='Subject', how='inner').dropna()
    #print(f'Merged DataFrame shape: {merged_df.shape}')
    #print(f'Merged DataFrame head: \n{merged_df.head()}')
    
    # ---------------------
    # Global Plot Settings
    # ---------------------
    # Set Seaborn theme for all plots
    sns.set_theme(style="whitegrid", context="paper")
    
    # Set global font and size for all plots
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize':10,
        'xtick.labelsize':8,
        'ytick.labelsize':8,
        'legend.fontsize':8,
        'figure.titlesize':12
    })

    # ----------------------------
    # Age Effects on Sway Metrics 
    # ----------------------------
    age_results = []
    age_reg_results = []
    
    n = len(sway_metrics)
    m = len(sway_conditions)
    fig, axes = plt.subplots(n, m, figsize=(3.2*m, 2.8*n), squeeze= False)
    
    panel_letter = ord('A')  # Start with 'A'
    
    for i, metric in enumerate(sway_metrics):
        for j, cond in enumerate(sway_conditions):

            ax = axes[i, j]

            metric_col = f'{metric}_{cond}'
            age_df = merged_df[['Age', metric_col]].dropna()

            age = age_df['Age'].values
            y = age_df[metric_col].values

            # Pearson correlation between age and the sway metric
            r, p_corr = stats.pearsonr(age, y)
            #print(f'Correlation between Age and {metric} ({cond}): Pearson r = {r:.3f}, p = {p_corr:.4f}')
            
            # Linear regression to assess the relationship between age and the sway metric
            model = sm.OLS(y, sm.add_constant(age)).fit()

            slope = model.params[1]
            intercept = model.params[0]
            r_squared = model.rsquared
            p_regression = model.pvalues[1]

            age_results.append({
                'Sway Metric': metric,
                'Condition': cond,
                'Pearson r': r,
                'Pearson p': p_corr,
            })
           
            age_reg_results.append({
                'Sway Metric': metric,
                'Condition': cond,
                'β': slope,
                'SE': model.bse[1], # Standard error of the slope
                'p': p_regression,
                'Regression R²': r_squared
            })
            print(f'Linear regression between Age and {metric} ({cond}): slope = {slope:.3f}, intercept = {intercept:.3f}, R^2 = {r_squared:.4f}, p = {p_regression:.4f}')
            print(f'Correlation between Age and {metric} ({cond}): Pearson r = {r:.3f}, p = {p_corr:.4f}')
            
            # Plot scatter plot with regression line
            sns.regplot(
                data=age_df,
                x="Age", 
                y=metric_col, 
                ax =ax,
                scatter_kws={'alpha':0.5, 's':15},
                line_kws={'color':'black', 'lw':1}
            ) 
            
            # Add panel letter annotation
            ax.text(-0.18, 1.05, chr(panel_letter), transform=ax.transAxes, 
                    fontsize=11, fontweight='bold', va='top')
            star = stars(p_corr)  # Get significance stars based on Pearson p-value
            # Stats box inside panel
            ax.text(0.02, 0.98,
                f'r={r:.2f}{star}\np={p_corr:.3f}\nR²={r_squared:.2f}',
                transform=ax.transAxes, fontsize=7, va='top', 
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', ec='gray', lw=0.5)
            )
            ax.set_title(f'{metric}/{cond}', pad=2)
            ax.set_xlabel('Age')
            ax.set_ylabel('Value')
            panel_letter += 1  # Increment panel letter for next subplot

    fig.suptitle('Age Effects on Sway Metrics', y=1.02)
    fig.tight_layout()
    # Save the figure with high resolution
    fig.savefig('AgeOnSway.png', dpi=600, bbox_inches='tight')
    plt.show()
    plt.close(fig)
    
    age_results_df = pd.DataFrame(age_results)
    age_results_df['Pearson r'] = age_results_df.apply(lambda row: f"{row['Pearson r']:.3f}{stars(row['Pearson p'])}", axis=1)
    age_results_df['Pearson p'] = age_results_df['Pearson p'].apply(lambda p: f"{p:.4f}")

    age_reg_results_df = pd.DataFrame(age_reg_results)
    age_reg_results_df['β'] = age_reg_results_df.apply(lambda row: f"{row['β']:.3f}{stars(row['p'])}", axis=1)
    age_reg_results_df['p'] = age_reg_results_df['p'].apply(lambda p: f"{p:.4f}")
    saveTablePNG(age_results_df, 'Age_Sway_Corr_Stats.png')
    saveTablePNG(age_reg_results_df, 'Age_Sway_RegStats.png')
    
    # ---------------------------
    # Age Effect on PI Metrics
    # ---------------------------
    pi_age_corr_results = []
    pi_age_reg_results = []
    for pi_metric in pi_metrics:
        age_df = merged_df[['Age', pi_metric]].dropna()

        age = age_df['Age'].values
        y = age_df[pi_metric].values

        r, p_corr = stats.pearsonr(age, y)
        model = sm.OLS(y, sm.add_constant(age)).fit()
        slope = model.params[1]
        intercept = model.params[0]
        r_squared = model.rsquared
        p_regression = model.pvalues[1]

        pi_age_corr_results.append({
            'PI Metric': pi_metric,
            'Pearson r': r,
            'Pearson p': p_corr,
        })
        
        pi_age_reg_results.append({
            'PI Metric': pi_metric,
            'β': slope,
            'SE': model.bse[1], # Standard error of the slope
            'p': p_regression,
            'Regression R²': r_squared
        })

        print(f'Correlation between Age and {pi_metric}: Pearson r = {r:.3f}, p = {p_corr:.4f}')
        print(f'Linear regression between Age and {pi_metric}: slope = {slope:.3f}, intercept = {intercept:.3f}, R^2 = {r_squared:.4f}, p = {p_regression:.4f}')

        pi_age_corr_results_df = pd.DataFrame(pi_age_corr_results)
        pi_age_corr_results_df['Pearson r'] = pi_age_corr_results_df.apply(lambda row: f"{row['Pearson r']:.3f}{stars(row['Pearson p'])}", axis=1)
        pi_age_corr_results_df['Pearson p'] = pi_age_corr_results_df['Pearson p'].apply(lambda p: f"{p:.4f}")

        pi_age_reg_results_df = pd.DataFrame(pi_age_reg_results)
        pi_age_reg_results_df['β'] = pi_age_reg_results_df.apply(lambda row: f"{row['β']:.3f}{stars(row['p'])}", axis=1)
        pi_age_reg_results_df['p'] = pi_age_reg_results_df['p'].apply(lambda p: f"{p:.4f}")
        saveTablePNG(pi_age_corr_results_df, 'Age_PI_Corr_Stats.png')
        saveTablePNG(pi_age_reg_results_df, 'Age_PI_Reg_Stats.png')
            
    # ------------------------------------------------------------------------------
    # Canonical Correlation Analysis(CCA) between Sway Metrics Ratios and PI Metrics
    # ------------------------------------------------------------------------------
    results = []
    results_resid = []
    loadings_results = []
    loadings_results_resid = []

    for cond in sway_conditions:
        
        # Skip the baseline condition for the main CCA analysis between sway metrics ratios and PI metrics, as it serves as the reference for the ratios
        if cond == 'EO_stable':
           continue  # Skip baseline condition
        
        sway_columns = [f'log_{metric}_ratio_{cond}' for metric in sway_metrics] # Use log ratios for CCA
        df_cond = merged_df[sway_columns + pi_metrics + ['Age']].dropna()
        
        #print(f'Canonical Correlations for condition: {cond}')
        # Canonical Correlation Analysis with Permutation Test for PI Metrics
        cca_pi =  runCCA(df_cond, sway_columns, pi_metrics, cond)
        
        # Wilks' Lambda Test for PI Metrics
        wilks_lambda_pi, chi2_stat_pi, df_chi2_pi, p_wilks_pi = wilksLambdaTest(canonical_corrs=cca_pi['canonical_corr'], n_samples=df_cond.shape[0], p=len(sway_columns), q=len(pi_metrics))

        # Residualize sway metrics ratios and PI metrics with respect to age
        sway_resid = residualize(df_cond, cols=sway_columns, covariate_col='Age') # Residualize sway metrics ratios in relation to age
        pi_resid = residualize(df_cond, cols=pi_metrics, covariate_col='Age') # Residualize PI metrics in relation to age
        df_resid = pd.concat([sway_resid, pi_resid], axis=1) # Combine residualized data

        #print(f'Canonical Correlations for condition: {cond} (Age-residualized)')
        # Canonical Correlation Analysis with Permutation Test for PI Metrics (Age-residualized) to control for age effects
        cca_resid = runCCA(df_resid, sway_columns, pi_metrics, f"{cond} (Age-resid)")

        # Wilks' Lambda Test for PI Metrics (Age-resid) for
        wilks_lambda_resid, chi2_stat_resid, df_chi2_resid, p_wilks_resid = wilksLambdaTest(canonical_corrs=cca_resid['canonical_corr'], n_samples=df_cond.shape[0], p=len(sway_columns), q=len(pi_metrics))
        
        results.append({
            'Condition': cond,
            #'n_samples': df_cond.shape[0], # of samples
            #'n_sway_metrics': len(sway_columns), # of sway metrics
            #'n_pi_metrics': len(pi_metrics), # of PI metrics
            'CC1 r': cca_pi['canonical_corr'][0],
            'CC1 p': cca_pi['p_values'][0],
            'CC2 r': cca_pi['canonical_corr'][1] if len(cca_pi['canonical_corr']) > 1 else np.nan,
            'CC2 p': cca_pi['p_values'][1] if len(cca_pi['p_values']) > 1 else np.nan,
            #'wilks_lambda_pi': wilks_lambda_pi,
            #'chi2_pi': chi2_stat_pi,
            #'p_wilks_pi': p_wilks_pi,
            #'df_chi2_pi': df_chi2_pi,
        })
        results_resid.append({
            'Condition': cond,
            'CC1 Resid r': cca_resid['canonical_corr'][0],
            'CC1 Resid p': cca_resid['p_values'][0],
            'CC2 Resid r': cca_resid['canonical_corr'][1] if len(cca_resid['canonical_corr']) > 1 else np.nan,
            'CC2 Resid p': cca_resid['p_values'][1] if len(cca_resid['p_values']) > 1 else np.nan,
            #'wilks_lambda_resid': wilks_lambda_resid,
            #'chi2_resid': chi2_stat_resid,
            #'p_wilks_resid': p_wilks_resid,
            #'df_chi2_resid': df_chi2_resid
        })

        loadings_results.append({
            'Condition': cond,
            'x_loadings': cca_pi['x_loadings'],
            'y_loadings': cca_pi['y_loadings'],
        })
        
        loadings_results_resid.append({
            'Condition': cond,
            'x_loadings_resid': cca_resid['x_loadings'],
            'y_loadings_resid': cca_resid['y_loadings']
        })

    results_df = pd.DataFrame(results)
    results_df['CC1 p'] = results_df.apply(lambda row: f"{row['CC1 p']:.3f}{stars(row['CC1 p'])}", axis=1) 
    results_df['CC2 p'] = results_df.apply(lambda row: f"{row['CC2 p']:.3f}{stars(row['CC2 p'])}", axis=1)
    results_path = os.path.join(root_dir, 'cca_results.csv')
    results_df.to_csv(results_path, index=False)
    #print(f'CCA/Permutation/Wilks PI results saved to {results_path}')

    results_resid_df = pd.DataFrame(results_resid)
    results_resid_df['CC1 Resid p'] = results_resid_df.apply(lambda row: f"{row['CC1 Resid p']:.3f}{stars(row['CC1 Resid p'])}", axis=1) 
    results_resid_df['CC2 Resid p'] = results_resid_df.apply(lambda row: f"{row['CC2 Resid p']:.3f}{stars(row['CC2 Resid p'])}", axis=1)
    results_resid_path = os.path.join(root_dir, 'cca_resid_results.csv')
    results_resid_df.to_csv(results_resid_path, index=False)
    #print(f'CCA/Permutation/Wilks PI-resid results saved to {results_resid_path}')

    loadings_results_df = pd.DataFrame(loadings_results)
    loadings_results_path = os.path.join(root_dir, 'cca_loadings.csv')
    loadings_results_df.to_csv(loadings_results_path, index=False)
    #print(f'CCA PI Loadings results saved to {loadings_results_path}')

    loadings_results_resid_df = pd.DataFrame(loadings_results_resid)
    loadings_results_resid_path = os.path.join(root_dir, 'cca_resid_loadings.csv')
    loadings_results_resid_df.to_csv(loadings_results_resid_path, index=False)
    #print(f'CCA  PI-resid Loadings results saved to {loadings_results_resid_path}')

    saveTablePNG(results_df, 'CCA_Results.png')
    saveTablePNG(results_resid_df, 'CCA_Resid_Results.png')

    print("CCA Loadings")
    for idx, row in loadings_results_df.iterrows():
        fig, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(
            row['x_loadings'],
            cmap='vlag',
            center=0,
            annot=True,
            fmt=".2f",
            cbar_kws={'label': 'Canonical Loading'},
            ax=ax   
        )
        ax.set_title(f"CCA Loadings/ {row['Condition']}")
        fig.tight_layout()
        fig.savefig(f"CCA_Loadings_{row['Condition']}.png", dpi=600, bbox_inches='tight')
        plt.close(fig)
        
        print(f"\nCondition: {row['Condition']}")
        print("\nX Loadings(Sway Ratios):")
        print(row['x_loadings'])
        print("\nY Loadings(PI Metrics):")
        print(row['y_loadings'])

    print("CCA Resid Loadings")
    for idx, row in loadings_results_resid_df.iterrows():
        fig, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(
            row['x_loadings_resid'],
            cmap='vlag',
            center=0,
            annot=True,
            fmt=".2f",
            cbar_kws={'label': 'Canonical Loading'},
            ax=ax   
        )
        ax.set_title(f"CCA Resid Loadings/ {row['Condition']}")
        fig.tight_layout()
        fig.savefig(f"CCA_Resid_Loadings_{row['Condition']}.png", dpi=600, bbox_inches='tight')
        plt.close(fig)
        
        print(f"\nCondition: {row['Condition']}")
        print("\nX Loadings Resid(Sway Ratios):")
        print(row['x_loadings_resid'])
        print("\nY Loadings Resid(PI Metrics):")
        print(row['y_loadings_resid'])

# Run the main function
if __name__ == "__main__":
    main()