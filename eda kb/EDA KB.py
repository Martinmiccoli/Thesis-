import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from collections import Counter
import numpy as np

OUTPUT_DIR = r'C:\Users\marti\Desktop\Local backup Thesis\data understaning kb'

# Carica dati
data = []
with open(r'C:\Users\marti\Desktop\Local backup Thesis\data understaning kb\kb_chunked.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)

# Estrai informazioni dalle proposizioni
all_specializations = []
all_doc_titles = []
doc_title_per_chunk = []
spec_per_chunk = []

for idx, row in df.iterrows():
    specs = row['metadata']['specializations']
    titles = row['metadata']['doc_titles']

    all_specializations.extend(specs)
    all_doc_titles.extend(titles)
    doc_title_per_chunk.append(len(set(titles)))
    spec_per_chunk.append(len(set(specs)))

df['num_unique_docs'] = doc_title_per_chunk
df['num_unique_specs'] = spec_per_chunk

# Conteggi
spec_counts = Counter(all_specializations)
doc_counts = Counter(all_doc_titles)

print("=== STATISTICHE DETTAGLIATE ===")
print(f"\nNumero totale chunks: {len(df)}")
print(f"Numero totale proposizioni: {df['num_propositions'].sum()}")
print(f"Numero documenti unici: {len(doc_counts)}")
print(f"Numero specializzazioni uniche: {len(spec_counts)}")
print(f"\nToken count - Media: {df['token_count'].mean():.1f}, Min: {df['token_count'].min()}, Max: {df['token_count'].max()}")
print(f"Coherence score - Media: {df['coherence_score'].mean():.3f}, Min: {df['coherence_score'].min():.3f}, Max: {df['coherence_score'].max():.3f}")
print(f"Num propositions - Media: {df['num_propositions'].mean():.1f}, Min: {df['num_propositions'].min()}, Max: {df['num_propositions'].max()}")

print("\n=== TOP 10 SPECIALIZZAZIONI ===")
for spec, count in spec_counts.most_common(10):
    print(f"{spec}: {count} chunks")

print("\n=== TOP 10 DOCUMENTI ===")
for doc, count in doc_counts.most_common(10):
    print(f"{doc}: {count} chunks")


# ==== PLOT 1: Distribuzione Specializzazioni ====
spec_df = pd.DataFrame(spec_counts.most_common(), columns=['Specialization', 'Count'])
spec_df = spec_df.sort_values('Count', ascending=True)

fig1, ax1 = plt.subplots(figsize=(10, max(6, len(spec_df) * 0.3)))
colors = plt.get_cmap('viridis')(np.linspace(0, 1, len(spec_df)))
ax1.barh(spec_df['Specialization'], spec_df['Count'], color=colors)
ax1.set_xlabel('Numero di Chunks')
ax1.set_ylabel('Specializzazione')
ax1.set_title('Distribuzione dei Chunks per Specializzazione')
plt.tight_layout()
fig1.savefig(f'{OUTPUT_DIR}\\plot1_specializations.png', dpi=150)
plt.close(fig1)
print("\n✓ Plot 1 salvato: plot1_specializations.png")


# ==== PLOT 2: Distribuzione Token Count con Coherence Score ====
fig2, ax2 = plt.subplots(figsize=(10, 6))
scatter = ax2.scatter(df['token_count'], df['coherence_score'],
                      s=df['num_propositions'] * 10,
                      c=df['num_unique_specs'],
                      cmap='plasma', alpha=0.7, edgecolors='white', linewidth=0.5)
ax2.axhline(y=df['coherence_score'].mean(), color='red', linestyle='--',
            label=f"Media: {df['coherence_score'].mean():.3f}")
ax2.set_xlabel('Token Count')
ax2.set_ylabel('Coherence Score')
ax2.set_title('Token Count vs Coherence Score (dimensione = num proposizioni)')
ax2.legend()
cbar = plt.colorbar(scatter, ax=ax2)
cbar.set_label('Num Specializzazioni')
plt.tight_layout()
fig2.savefig(f'{OUTPUT_DIR}\\plot2_token_coherence.png', dpi=150)
plt.close(fig2)
print("✓ Plot 2 salvato: plot2_token_coherence.png")


# ==== PLOT 3: Distribuzione delle metriche (Box plots) ====
fig3, axes3 = plt.subplots(1, 3, figsize=(12, 4))

axes3[0].boxplot(df['token_count'], patch_artist=True,
                 boxprops=dict(facecolor='lightblue'))
axes3[0].set_title('Token Count')

axes3[1].boxplot(df['coherence_score'], patch_artist=True,
                 boxprops=dict(facecolor='lightgreen'))
axes3[1].set_title('Coherence Score')

axes3[2].boxplot(df['num_propositions'], patch_artist=True,
                 boxprops=dict(facecolor='lightcoral'))
axes3[2].set_title('Num Propositions')

fig3.suptitle('Distribuzione delle Metriche dei Chunks')
plt.tight_layout()
fig3.savefig(f'{OUTPUT_DIR}\\plot3_metrics_distribution.png', dpi=150)
plt.close(fig3)
print("✓ Plot 3 salvato: plot3_metrics_distribution.png")


# ==== PLOT 4: Heatmap Correlazione ====
corr_matrix = df[['token_count', 'coherence_score', 'num_propositions', 'num_unique_docs', 'num_unique_specs']].corr()

fig4, ax4 = plt.subplots(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, ax=ax4, cbar_kws={'label': 'Correlazione'})
ax4.set_title('Matrice di Correlazione tra le Metriche')
plt.tight_layout()
fig4.savefig(f'{OUTPUT_DIR}\\plot4_correlation_heatmap.png', dpi=150)
plt.close(fig4)
print("✓ Plot 4 salvato: plot4_correlation_heatmap.png")


# ==== PLOT 5: Distribuzione Chunks Multi-Domain ====
multi_domain_df = df.groupby('num_unique_specs').size().reset_index(name='count')
multi_domain_df['type'] = multi_domain_df['num_unique_specs'].apply(
    lambda x: 'Single Domain' if x == 1 else f'{x} Domains'
)

fig5, ax5 = plt.subplots(figsize=(8, 6))
wedges, texts, autotexts = ax5.pie(multi_domain_df['count'], labels=multi_domain_df['type'],
                                    autopct=lambda p: f'{p:.1f}%\n({int(p * sum(multi_domain_df["count"]) / 100)})',
                                    colors=plt.get_cmap('RdBu')(np.linspace(0.2, 0.8, len(multi_domain_df))))
ax5.set_title('Chunks Single-Domain vs Multi-Domain')
plt.tight_layout()
fig5.savefig(f'{OUTPUT_DIR}\\plot5_multi_domain.png', dpi=150)
plt.close(fig5)
print("✓ Plot 5 salvato: plot5_multi_domain.png")


# ==== PLOT 6: Top Documenti ====
doc_df = pd.DataFrame(doc_counts.most_common(15), columns=['Document', 'Count'])
doc_df = doc_df.sort_values('Count', ascending=True)

fig6, ax6 = plt.subplots(figsize=(10, 6))
colors6 = plt.get_cmap('YlOrRd')(np.linspace(0.3, 0.9, len(doc_df)))
ax6.barh(doc_df['Document'], doc_df['Count'], color=colors6)
ax6.set_xlabel('Numero di Chunks')
ax6.set_ylabel('Documento')
ax6.set_title('Top 15 Documenti per Numero di Chunks')
plt.tight_layout()
fig6.savefig(f'{OUTPUT_DIR}\\plot6_top_documents.png', dpi=150)
plt.close(fig6)
print("✓ Plot 6 salvato: plot6_top_documents.png")


# ==== PLOT 7: Histogram Coherence Score ====
fig7, ax7 = plt.subplots(figsize=(10, 6))
ax7.hist(df['coherence_score'], bins=30, color='indianred', edgecolor='black', alpha=0.7)
ax7.axvline(x=df['coherence_score'].mean(), color='blue', linestyle='--',
            label=f"Media: {df['coherence_score'].mean():.3f}")
ax7.axvline(x=df['coherence_score'].median(), color='green', linestyle=':',
            label=f"Mediana: {df['coherence_score'].median():.3f}")
ax7.set_xlabel('Coherence Score')
ax7.set_ylabel('Frequenza')
ax7.set_title('Distribuzione Coherence Score')
ax7.legend()
plt.tight_layout()
fig7.savefig(f'{OUTPUT_DIR}\\plot7_coherence_histogram.png', dpi=150)
plt.close(fig7)
print("✓ Plot 7 salvato: plot7_coherence_histogram.png")


# ==== PLOT 8: Treemap - Gerarchia Specializzazioni ====
spec_data = []
for spec, count in spec_counts.items():
    main_cat = spec.split('/')[0].strip() if '/' in spec else spec.split('(')[0].strip()
    spec_data.append({
        'Main_Category': main_cat,
        'Specialization': spec,
        'Count': count
    })

spec_tree = pd.DataFrame(spec_data)

# Barplot raggruppato per categoria principale (alternativa a sunburst)
cat_counts = spec_tree.groupby('Main_Category')['Count'].sum().sort_values(ascending=True)
fig8, ax8 = plt.subplots(figsize=(10, max(6, len(cat_counts) * 0.4)))
colors8 = plt.get_cmap('viridis')(np.linspace(0, 1, len(cat_counts)))
ax8.barh(cat_counts.index, cat_counts.values, color=colors8)
ax8.set_xlabel('Numero di Chunks')
ax8.set_ylabel('Categoria Principale')
ax8.set_title('Gerarchia delle Specializzazioni (per Categoria)')
plt.tight_layout()
fig8.savefig(f'{OUTPUT_DIR}\\plot8_specialization_hierarchy.png', dpi=150)
plt.close(fig8)
print("✓ Plot 8 salvato: plot8_specialization_hierarchy.png")

print("\n=== ANALISI COMPLETATA ===")
print(f"Tutti i plot sono stati salvati in {OUTPUT_DIR}")
