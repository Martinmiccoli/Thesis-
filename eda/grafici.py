import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from matplotlib.gridspec import GridSpec

# Configura stile
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9

# Carica il dataset
data = []
with open("c:\\Users\\marti\\Desktop\\Local backup Thesis\\dataset_qa_completo.jsonl", 'r', encoding='utf-8') as f:
    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)

# Calcola statistiche
df['lunghezza_domanda'] = df['domanda'].str.len()
df['lunghezza_risposta'] = df['risposta'].str.len()
df['num_parole_domanda'] = df['domanda'].str.split().str.len()
df['num_parole_risposta'] = df['risposta'].str.split().str.len()

# ========== FIGURA 1: Distribuzione Specializzazioni (Barplot orizzontale compatto) ==========
fig1, ax1 = plt.subplots(figsize=(12, 8))
spec_counts = df['specializzazione'].value_counts().sort_values()
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(spec_counts)))
spec_counts.plot(kind='barh', ax=ax1, color=colors, edgecolor='black', linewidth=0.5)
ax1.set_xlabel('Numero di Q&A', fontweight='bold')
ax1.set_ylabel('Specializzazione', fontweight='bold')
ax1.set_title('Distribuzione delle Specializzazioni nel Dataset (N=300)', 
              fontweight='bold', fontsize=13, pad=15)
ax1.grid(axis='x', alpha=0.3, linestyle='--')
for i, v in enumerate(spec_counts.values):
    ax1.text(v + 0.15, i, str(v), va='center', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig("c:\\Users\\marti\\Desktop\\Local backup Thesis\\fig1_distribuzione_specializzazioni.png", bbox_inches='tight')
plt.close()

# ========== FIGURA 2: Top 15 Categorie ==========
fig2, ax2 = plt.subplots(figsize=(10, 6))
cat_counts = df['categoria'].value_counts().head(15).sort_values()
colors2 = plt.cm.Blues(np.linspace(0.4, 0.9, len(cat_counts)))
cat_counts.plot(kind='barh', ax=ax2, color=colors2, edgecolor='navy', linewidth=0.5)
ax2.set_xlabel('Frequenza', fontweight='bold')
ax2.set_ylabel('Categoria', fontweight='bold')
ax2.set_title('Top 15 Categorie più Frequenti', fontweight='bold', fontsize=13, pad=15)
ax2.grid(axis='x', alpha=0.3, linestyle='--')
for i, v in enumerate(cat_counts.values):
    ax2.text(v + 0.05, i, str(v), va='center', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig("c:\\Users\\marti\\Desktop\\Local backup Thesis\\fig2_top15_categorie.png", bbox_inches='tight')
plt.close()

# ========== FIGURA 3: Boxplot Lunghezze ==========
fig3, axes = plt.subplots(1, 2, figsize=(12, 5))

# Subplot 1: Domande
bp1 = axes[0].boxplot([df['lunghezza_domanda']], 
                       patch_artist=True,
                       widths=0.6,
                       boxprops=dict(facecolor='#636EFA', alpha=0.7),
                       medianprops=dict(color='red', linewidth=2),
                       whiskerprops=dict(linewidth=1.5),
                       capprops=dict(linewidth=1.5))
axes[0].set_ylabel('Numero di Caratteri', fontweight='bold')
axes[0].set_title('Lunghezza Domande', fontweight='bold', fontsize=12)
axes[0].set_xticklabels(['Domande'])
axes[0].grid(axis='y', alpha=0.3, linestyle='--')
axes[0].text(1.15, df['lunghezza_domanda'].median(), 
             f"Mediana: {df['lunghezza_domanda'].median():.0f}", 
             fontsize=9, color='red', fontweight='bold')

# Subplot 2: Risposte
bp2 = axes[1].boxplot([df['lunghezza_risposta']], 
                       patch_artist=True,
                       widths=0.6,
                       boxprops=dict(facecolor='#EF553B', alpha=0.7),
                       medianprops=dict(color='darkred', linewidth=2),
                       whiskerprops=dict(linewidth=1.5),
                       capprops=dict(linewidth=1.5))
axes[1].set_ylabel('Numero di Caratteri', fontweight='bold')
axes[1].set_title('Lunghezza Risposte', fontweight='bold', fontsize=12)
axes[1].set_xticklabels(['Risposte'])
axes[1].grid(axis='y', alpha=0.3, linestyle='--')
axes[1].text(1.15, df['lunghezza_risposta'].median(), 
             f"Mediana: {df['lunghezza_risposta'].median():.0f}", 
             fontsize=9, color='darkred', fontweight='bold')

fig3.suptitle('Distribuzione della Lunghezza di Domande e Risposte', 
              fontweight='bold', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("c:\\Users\\marti\\Desktop\\Local backup Thesis\\fig3_boxplot_lunghezze.png", bbox_inches='tight')
plt.close()

# ========== FIGURA 4: Scatter Plot ==========
fig4, ax4 = plt.subplots(figsize=(12, 7))
top_specs = df['specializzazione'].value_counts().head(10).index
df_top = df[df['specializzazione'].isin(top_specs)]

# Crea un colore per ogni specializzazione
spec_list = df_top['specializzazione'].unique()
colors_map = {spec: plt.cm.tab10(i) for i, spec in enumerate(spec_list)}

for spec in spec_list:
    subset = df_top[df_top['specializzazione'] == spec]
    ax4.scatter(subset['num_parole_domanda'], 
                subset['num_parole_risposta'],
                label=spec, 
                alpha=0.6, 
                s=80, 
                color=colors_map[spec],
                edgecolors='black',
                linewidth=0.5)

ax4.set_xlabel('Numero Parole Domanda', fontweight='bold')
ax4.set_ylabel('Numero Parole Risposta', fontweight='bold')
ax4.set_title('Relazione tra Lunghezza Domanda e Risposta (Top 10 Specializzazioni)', 
              fontweight='bold', fontsize=13, pad=15)
ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, framealpha=0.9)
ax4.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig("c:\\Users\\marti\\Desktop\\Local backup Thesis\\fig4_scatter_correlazione.png", bbox_inches='tight')
plt.close()

# ========== FIGURA 5: Heatmap Media Lunghezze ==========
fig5, ax5 = plt.subplots(figsize=(14, 5))
avg_by_spec = df.groupby('specializzazione').agg({
    'num_parole_risposta': 'mean',
    'num_parole_domanda': 'mean'
}).round(1).sort_values('num_parole_risposta', ascending=False).head(20)

# Prepara i dati per heatmap
heatmap_data = avg_by_spec[['num_parole_risposta', 'num_parole_domanda']].T

sns.heatmap(heatmap_data, 
            annot=True, 
            fmt='.1f', 
            cmap='RdYlGn', 
            ax=ax5,
            cbar_kws={'label': 'Numero Parole'},
            linewidths=0.5,
            linecolor='gray')

ax5.set_xlabel('Specializzazione', fontweight='bold')
ax5.set_ylabel('')
ax5.set_yticklabels(['Media Parole\nRisposta', 'Media Parole\nDomanda'], rotation=0)
ax5.set_title('Media Lunghezza Domande e Risposte per Specializzazione (Top 20)', 
              fontweight='bold', fontsize=13, pad=15)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("c:\\Users\\marti\\Desktop\\Local backup Thesis\\fig5_heatmap_medie.png", bbox_inches='tight')
plt.close()

# ========== FIGURA 6: Dashboard Statistiche ==========
fig6 = plt.figure(figsize=(14, 8))
gs = GridSpec(2, 2, figure=fig6, hspace=0.3, wspace=0.3)

# Subplot 1: Statistiche generali (tabella)
ax_table = fig6.add_subplot(gs[0, :])
ax_table.axis('off')

stats_data = [
    ['Totale Record (Q&A)', str(len(df))],
    ['Specializzazioni Uniche', str(df['specializzazione'].nunique())],
    ['Personas Uniche', str(df['Nome e Cognome'].nunique())],
    ['Categorie Uniche', str(df['categoria'].nunique())],
    ['Media Parole Domanda', f"{df['num_parole_domanda'].mean():.1f}"],
    ['Media Parole Risposta', f"{df['num_parole_risposta'].mean():.1f}"],
    ['Media Caratteri Domanda', f"{df['lunghezza_domanda'].mean():.0f}"],
    ['Media Caratteri Risposta', f"{df['lunghezza_risposta'].mean():.0f}"]
]

table = ax_table.table(cellText=stats_data,
                       colLabels=['Metrica', 'Valore'],
                       cellLoc='left',
                       loc='center',
                       colWidths=[0.6, 0.3])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Stile header
for i in range(2):
    table[(0, i)].set_facecolor('#636EFA')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Stile celle
for i in range(1, len(stats_data) + 1):
    for j in range(2):
        table[(i, j)].set_facecolor('#E6E6FA' if i % 2 == 0 else 'white')

ax_table.set_title('Statistiche Riassuntive del Dataset', 
                   fontweight='bold', fontsize=14, pad=20)

# Subplot 2: Istogramma distribuzione parole domande
ax_hist1 = fig6.add_subplot(gs[1, 0])
ax_hist1.hist(df['num_parole_domanda'], bins=20, color='#636EFA', 
              alpha=0.7, edgecolor='black')
ax_hist1.set_xlabel('Numero Parole', fontweight='bold')
ax_hist1.set_ylabel('Frequenza', fontweight='bold')
ax_hist1.set_title('Distribuzione Parole Domande', fontweight='bold')
ax_hist1.grid(alpha=0.3, linestyle='--')
ax_hist1.axvline(df['num_parole_domanda'].mean(), color='red', 
                 linestyle='--', linewidth=2, label=f"Media: {df['num_parole_domanda'].mean():.1f}")
ax_hist1.legend()

# Subplot 3: Istogramma distribuzione parole risposte
ax_hist2 = fig6.add_subplot(gs[1, 1])
ax_hist2.hist(df['num_parole_risposta'], bins=20, color='#EF553B', 
              alpha=0.7, edgecolor='black')
ax_hist2.set_xlabel('Numero Parole', fontweight='bold')
ax_hist2.set_ylabel('Frequenza', fontweight='bold')
ax_hist2.set_title('Distribuzione Parole Risposte', fontweight='bold')
ax_hist2.grid(alpha=0.3, linestyle='--')
ax_hist2.axvline(df['num_parole_risposta'].mean(), color='darkred', 
                 linestyle='--', linewidth=2, label=f"Media: {df['num_parole_risposta'].mean():.1f}")
ax_hist2.legend()

plt.savefig('fig6_dashboard_statistiche.png', bbox_inches='tight')
plt.close()

print("✓ Tutte le immagini PNG sono state generate con successo!")
print("\nFile PNG generati:")
print("- fig1_distribuzione_specializzazioni.png")
print("- fig2_top15_categorie.png")
print("- fig3_boxplot_lunghezze.png")
print("- fig4_scatter_correlazione.png")
print("- fig5_heatmap_medie.png")
print("- fig6_dashboard_statistiche.png")