# Caminhos dos dados locais
RAW_EARTHQUAKES_PGA_PATH = 'earthquakes_pga.csv'
RAW_EARTHQUAKES_PSA_PATH = 'earthquakes_psa_earthquakeid.csv'
PSA_PUBLICATIONS_DIR = 'publicacoes_psa'
PSA_PUBLICATION_VERSION = 'v0005'
DEFAULT_PSA_V2_DIR = 'publicacoes_psa/v0005'
ANALYSIS_MAGNITUDE_COLUMN = 'gcmt_mw'

# Flags de controle de execução
LOAD_TRAINED_MODELS = False
HIPERPARAMETERS_TUNING = False
USE_CLUSTER_SPECIFIC_TUNING = False

# Configurações gerais
RANDOM_STATE = 42

# Caminhos de diretórios
RESULTS_DIR = './paper_1_results_revised/'
TRAINED_PIPELINES_DIR = './paper_1_results_revised/trained_pipelines/'

# Features Numéricas para Modelagem (Exclui o Target, substitui ângulo bruto pelo log)
MODEL_NUM_FEATURES = [
    'magnitude', 'calculated_epicentral_distance', 'depth', 
    'log_incidence_angle', 'calculated_hypocentral_distance', 
    'source_off_shore'
]

# Features usadas na detecção de Outliers (Inclui o Target e as mesmas features do modelo)
OUTLIER_FEATURES = MODEL_NUM_FEATURES + ['peak_ground_acceleration']

# Features Numéricas para Modelagem no contrato v2 (usa gcmt_mw como magnitude da análise)
V2_MODEL_NUM_FEATURES = [
    ANALYSIS_MAGNITUDE_COLUMN, 'calculated_epicentral_distance', 'depth',
    'log_incidence_angle', 'calculated_hypocentral_distance',
    'source_off_shore'
]

# Features usadas na detecção de Outliers no contrato v2
V2_OUTLIER_FEATURES = V2_MODEL_NUM_FEATURES + ['peak_ground_acceleration']

# Configuração padrão do split em estações conhecidas (contrato v2)
V2_TEST_EVENT_COUNT = 13
V2_TARGET_TEST_RATIO = 0.2
V2_LOF_N_NEIGHBORS = 200

# Atributos brutos exigidos antes da engenharia de atributos no contrato v2
V2_REQUIRED_RAW_FEATURES = [
    'calculated_epicentral_distance',
    'depth',
    'calculated_incidence_angle',
    'calculated_hypocentral_distance',
    'source_off_shore',
]

CLUSTER_COLUMNS = [
    'clusters_spectral_coefs', 'clusters_spectral_means', 
    'clusters_spectral_horiz_means', 'clusters_spectral_vert_means'
]

# Valores otimizados de K (Método do Cotovelo) para cada tipo de espectro
OPTIMAL_K_VALUES = {
    'spectral_coefs': 5,
    'spectral_means': 4,
    'spectral_horiz_means': 4,
    'spectral_vert_means': 3
}