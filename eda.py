import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ================================
# TITANIC DATASET (Built-in)
# ================================
df = sns.load_dataset('titanic')

print("=" * 50)
print("TITANIC DATASET - EDA")
print("=" * 50)

# ================================
# 1. DATA CLEANING
# ================================
print("\n--- Shape ---")
print(df.shape)

print("\n--- Missing Values ---")
print(df.isnull().sum())

# Fill missing age with median
df['age'].fillna(df['age'].median(), inplace=True)

# Fill missing embarked with mode
df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

# Drop deck column (too many missing)
df.drop(columns=['deck'], inplace=True)

print("\n--- After Cleaning ---")
print(df.isnull().sum())

print("\n--- Basic Statistics ---")
print(df.describe())

# ================================
# 2. EDA VISUALIZATIONS
# ================================
sns.set_style("whitegrid")
fig, axes = plt.subplots(3, 2, figsize=(16, 18))
fig.suptitle('Titanic Dataset - Exploratory Data Analysis', 
             fontsize=18, fontweight='bold')

# Plot 1: Survival Count
sns.countplot(data=df, x='survived', ax=axes[0, 0],
              palette=['#e74c3c', '#2ecc71'])
axes[0, 0].set_title('Survival Count', fontweight='bold')
axes[0, 0].set_xticklabels(['Not Survived', 'Survived'])
axes[0, 0].set_xlabel('')
for p in axes[0, 0].patches:
    axes[0, 0].annotate(f'{int(p.get_height())}',
                        (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=12)

# Plot 2: Survival by Gender
sns.countplot(data=df, x='sex', hue='survived', ax=axes[0, 1],
              palette=['#e74c3c', '#2ecc71'])
axes[0, 1].set_title('Survival by Gender', fontweight='bold')
axes[0, 1].legend(['Not Survived', 'Survived'])

# Plot 3: Age Distribution
axes[1, 0].hist(df['age'], bins=30, color='steelblue', 
                edgecolor='white', linewidth=0.8)
axes[1, 0].axvline(df['age'].mean(), color='red', linestyle='--',
                    label=f'Mean: {df["age"].mean():.1f}')
axes[1, 0].axvline(df['age'].median(), color='green', linestyle='--',
                    label=f'Median: {df["age"].median():.1f}')
axes[1, 0].set_title('Age Distribution', fontweight='bold')
axes[1, 0].set_xlabel('Age')
axes[1, 0].set_ylabel('Count')
axes[1, 0].legend()

# Plot 4: Survival by Passenger Class
sns.countplot(data=df, x='pclass', hue='survived', ax=axes[1, 1],
              palette=['#e74c3c', '#2ecc71'])
axes[1, 1].set_title('Survival by Passenger Class', fontweight='bold')
axes[1, 1].set_xlabel('Passenger Class')
axes[1, 1].legend(['Not Survived', 'Survived'])

# Plot 5: Fare Distribution
axes[2, 0].hist(df['fare'], bins=40, color='coral', 
                edgecolor='white', linewidth=0.8)
axes[2, 0].axvline(df['fare'].mean(), color='blue', linestyle='--',
                    label=f'Mean: {df["fare"].mean():.1f}')
axes[2, 0].set_title('Fare Distribution', fontweight='bold')
axes[2, 0].set_xlabel('Fare')
axes[2, 0].set_ylabel('Count')
axes[2, 0].legend()

# Plot 6: Survival by Embarkation Point
sns.countplot(data=df, x='embarked', hue='survived', ax=axes[2, 1],
              palette=['#e74c3c', '#2ecc71'])
axes[2, 1].set_title('Survival by Embarkation Point', fontweight='bold')
axes[2, 1].set_xlabel('Embarked (C=Cherbourg, Q=Queenstown, S=Southampton)')
axes[2, 1].legend(['Not Survived', 'Survived'])

plt.tight_layout()
plt.savefig('titanic_eda.png', bbox_inches='tight', dpi=150)
plt.show()
print("\nEDA chart saved as titanic_eda.png!")

# ================================
# 3. CORRELATION HEATMAP
# ================================
fig2, ax = plt.subplots(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, linewidths=0.5)
ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', bbox_inches='tight', dpi=150)
plt.show()
print("Correlation heatmap saved!")

# ================================
# 4. KEY INSIGHTS
# ================================
print("\n" + "=" * 50)
print("KEY INSIGHTS")
print("=" * 50)
survival_rate = df['survived'].mean() * 100
print(f"Overall Survival Rate: {survival_rate:.1f}%")

female_survival = df[df['sex']=='female']['survived'].mean() * 100
male_survival = df[df['sex']=='male']['survived'].mean() * 100
print(f"Female Survival Rate: {female_survival:.1f}%")
print(f"Male Survival Rate: {male_survival:.1f}%")

for cls in [1, 2, 3]:
    rate = df[df['pclass']==cls]['survived'].mean() * 100
    print(f"Class {cls} Survival Rate: {rate:.1f}%")