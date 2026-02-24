import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import seaborn as sns

# Configurazione stile
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Carica dati
data = []
with open('C:\\Users\\marti\\Desktop\\Local backup Thesis\\Data understaning Dataset\\dataset_qa_completo.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)

# Aggiungi lunghezze
df['len_domanda'] = df['domanda'].apply(lambda x: len(x.split()))
df['len_risposta'] = df['risposta'].apply(lambda x: len(x.split()))

print("=== STATISTICHE DATASET ===")
print(f"Totale record: {len(df)}")
print(f"Specializzazioni uniche: {df['specializzazione'].nunique()}")
print(f"Persone uniche: {df['Nome e Cognome'].nunique()}")
print(f"Categorie uniche: {df['categoria'].nunique()}")
print(f"\nDomanda - Media: {df['len_domanda'].mean():.1f} parole")
print(f"Risposta - Media: {df['len_risposta'].mean():.1f} parole")

output_dir = 'C:\\Users\\marti\\Desktop\\Local backup Thesis\\Data understaning Dataset\\'

# ============ PLOT 1: Distribuzione Specializzazioni (Bar Chart) ============
fig, ax = plt.subplots(figsize=(12, 8))
spec_counts = df['specializzazione'].value_counts()
colors = plt.cm.viridis(np.linspace(0, 1, len(spec_counts)))
spec_counts.plot(kind='barh', ax=ax, color=colors, edgecolor='black', linewidth=0.5)
ax.set_xlabel('Numero di Q&A', fontsize=12, fontweight='bold')
ax.set_ylabel('Specializzazione', fontsize=12, fontweight='bold')
ax.set_title('Distribuzione delle Q&A per Specializzazione', fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir + 'dataset_plot1_specializations.png', dpi=300, bbox_inches='tight')
print("✓ Plot 1 salvato: dataset_plot1_specializations.png")
plt.close()


# ============ PLOT 2: Distribuzione Categorie (Top 15) ============
fig, ax = plt.subplots(figsize=(10, 6))
cat_counts = df['categoria'].value_counts().head(15)
colors = plt.cm.plasma(np.linspace(0, 1, len(cat_counts)))
cat_counts.plot(kind='barh', ax=ax, color=colors, edgecolor='black', linewidth=0.5)
ax.set_xlabel('Numero di Q&A', fontsize=12, fontweight='bold')
ax.set_ylabel('Categoria', fontsize=12, fontweight='bold')
ax.set_title('Top 15 Categorie per Frequenza', fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir + 'dataset_plot2_categories.png', dpi=300, bbox_inches='tight')
print("✓ Plot 2 salvato: dataset_plot2_categories.png")
plt.close()


# ============ PLOT 3: Distribuzione Lunghezza Domande e Risposte ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram domande
axes[0].hist(df['len_domanda'], bins=20, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].axvline(df['len_domanda'].mean(), color='red', linestyle='--', linewidth=2, 
                label=f'Media: {df["len_domanda"].mean():.1f}')
axes[0].axvline(df['len_domanda'].median(), color='green', linestyle=':', linewidth=2,
                label=f'Mediana: {df["len_domanda"].median():.1f}')
axes[0].set_xlabel('Numero di Parole', fontsize=11, fontweight='bold')
axes[0].set_ylabel('Frequenza', fontsize=11, fontweight='bold')
axes[0].set_title('Distribuzione Lunghezza Domande', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Histogram risposte
axes[1].hist(df['len_risposta'], bins=25, color='coral', edgecolor='black', alpha=0.7)
axes[1].axvline(df['len_risposta'].mean(), color='red', linestyle='--', linewidth=2,
                label=f'Media: {df["len_risposta"].mean():.1f}')
axes[1].axvline(df['len_risposta'].median(), color='green', linestyle=':', linewidth=2,
                label=f'Mediana: {df["len_risposta"].median():.1f}')
axes[1].set_xlabel('Numero di Parole', fontsize=11, fontweight='bold')
axes[1].set_ylabel('Frequenza', fontsize=11, fontweight='bold')
axes[1].set_title('Distribuzione Lunghezza Risposte', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir + 'dataset_plot3_length_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Plot 3 salvato: dataset_plot3_length_distribution.png")
plt.close()


# ============ PLOT 4: Box Plot Comparativo Lunghezze ============
fig, ax = plt.subplots(figsize=(10, 6))
box_data = [df['len_domanda'], df['len_risposta']]
bp = ax.boxplot(box_data, labels=['Domande', 'Risposte'], patch_artist=True,
                notch=True, showmeans=True,
                boxprops=dict(facecolor='lightblue', edgecolor='black', linewidth=1.5),
                whiskerprops=dict(color='black', linewidth=1.5),
                capprops=dict(color='black', linewidth=1.5),
                medianprops=dict(color='red', linewidth=2),
                meanprops=dict(marker='D', markerfacecolor='green', markeredgecolor='black', markersize=8))
ax.set_ylabel('Numero di Parole', fontsize=12, fontweight='bold')
ax.set_title('Confronto Lunghezza Domande vs Risposte', fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir + 'dataset_plot4_boxplot_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Plot 4 salvato: dataset_plot4_boxplot_comparison.png")
plt.close()


# ============ PLOT 5: Scatter Plot Lunghezza Domanda vs Risposta ============
fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(df['len_domanda'], df['len_risposta'], 
                     c=df['specializzazione'].astype('category').cat.codes,
                     cmap='tab20', alpha=0.6, s=50, edgecolor='black', linewidth=0.5)
ax.set_xlabel('Lunghezza Domanda (parole)', fontsize=12, fontweight='bold')
ax.set_ylabel('Lunghezza Risposta (parole)', fontsize=12, fontweight='bold')
ax.set_title('Correlazione Lunghezza Domanda - Risposta', fontsize=14, fontweight='bold', pad=20)
ax.grid(alpha=0.3)

# Calcola correlazione
corr = df['len_domanda'].corr(df['len_risposta'])
ax.text(0.05, 0.95, f'Correlazione: {corr:.3f}', 
        transform=ax.transAxes, fontsize=11, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig(output_dir + 'dataset_plot5_scatter_length.png', dpi=300, bbox_inches='tight')
print("✓ Plot 5 salvato: dataset_plot5_scatter_length.png")
plt.close()


# ============ PLOT 6: Heatmap Categorie per Specializzazione ============
# Crea matrice di contingenza (top 10 spec x top 10 cat)
top_specs = df['specializzazione'].value_counts().head(10).index
top_cats = df['categoria'].value_counts().head(10).index
df_filtered = df[df['specializzazione'].isin(top_specs) & df['categoria'].isin(top_cats)]
contingency = pd.crosstab(df_filtered['specializzazione'], df_filtered['categoria'])

fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(contingency, annot=True, fmt='d', cmap='YlOrRd', 
            linewidths=0.5, linecolor='gray', cbar_kws={'label': 'Frequenza'},
            ax=ax)
ax.set_xlabel('Categoria', fontsize=12, fontweight='bold')
ax.set_ylabel('Specializzazione', fontsize=12, fontweight='bold')
ax.set_title('Heatmap: Categorie per Specializzazione (Top 10)', fontsize=14, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(output_dir + 'dataset_plot6_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Plot 6 salvato: dataset_plot6_heatmap.png")
plt.close()


# ============ PLOT 7: Pie Chart Distribuzione Macro-Categorie ============
# Raggruppa categorie simili
macro_categories = {
    'Definizioni': 'Concetti Base',
    'Processi': 'Operazioni',
    'Strumenti': 'Tecnologie',
    'Best Practice': 'Metodologie',
    'Metriche': 'Misurazione',
    'Applicazioni': 'Use Cases',
}

df['macro_categoria'] = df['categoria'].map(macro_categories).fillna('Altro')
macro_counts = df['macro_categoria'].value_counts()

fig, ax = plt.subplots(figsize=(10, 8))
colors_pie = plt.cm.Set3(np.linspace(0, 1, len(macro_counts)))
wedges, texts, autotexts = ax.pie(macro_counts, labels=macro_counts.index, autopct='%1.1f%%',
                                    colors=colors_pie, startangle=90, 
                                    wedgeprops=dict(edgecolor='black', linewidth=1.5))
for autotext in autotexts:
    autotext.set_color('black')
    autotext.set_fontsize(11)
    autotext.set_fontweight('bold')
ax.set_title('Distribuzione Macro-Categorie', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(output_dir + 'dataset_plot7_macro_categories.png', dpi=300, bbox_inches='tight')
print("✓ Plot 7 salvato: dataset_plot7_macro_categories.png")
plt.close()


# ============ STATISTICHE FINALI ============
print("\n=== STATISTICHE DETTAGLIATE ===")
print(f"\nBilanciamento dataset:")
print(f"  - Record per specializzazione: {df['specializzazione'].value_counts().unique()}")
print(f"  - Percentuale per classe: {100/df['specializzazione'].nunique():.2f}%")
print(f"\nEterogeneità:")
print(f"  - Categorie uniche: {df['categoria'].nunique()}")
print(f"  - Ratio categorie/record: {df['categoria'].nunique()/len(df):.2%}")

print("\n=== ANALISI COMPLETATA ===")
print(f"Tutti i plot sono stati salvati in {output_dir}")