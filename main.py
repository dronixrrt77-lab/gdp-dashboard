import streamlit as st
import neat
import pickle
import io

st.title("⚡ Régulateur de Tension IA")

# 1. CONFIGURATION INTÉGRÉE (Plus besoin de fichier externe !)
config_str = """
[NEAT]
fitness_criterion     = max
fitness_threshold     = 100
pop_size              = 50
reset_on_extinction   = False
no_fitness_termination = False

[DefaultGenome]
activation_default      = sigmoid
activation_mutate_rate  = 0.0
activation_options      = sigmoid
aggregation_default     = sum
aggregation_mutate_rate = 0.0
aggregation_options     = sum
bias_init_mean          = 0.0
bias_init_stdev         = 1.0
bias_max_value          = 30.0
bias_min_value          = -30.0
bias_mutate_power       = 0.5
bias_mutate_rate        = 0.7
bias_replace_rate       = 0.1
compatibility_disjoint_coefficient = 1.0
compatibility_weight_coefficient   = 0.5
conn_add_prob           = 0.5
conn_delete_prob        = 0.5
enabled_default         = True
enabled_mutate_rate     = 0.01
feed_forward            = True
initial_connection      = full
node_add_prob           = 0.2
node_delete_prob        = 0.2
num_hidden              = 0
num_inputs              = 2
num_outputs             = 1
response_init_mean      = 1.0
response_init_stdev     = 0.0
response_max_value      = 30.0
response_min_value      = -30.0
response_mutate_power   = 0.0
response_mutate_rate    = 0.0
response_replace_rate   = 0.0
weight_init_mean        = 0.0
weight_init_stdev       = 1.0
weight_max_value        = 30
weight_min_value        = -30
weight_mutate_power     = 0.5
weight_mutate_rate      = 0.8
weight_replace_rate     = 0.1

[DefaultReproduction]
elitism            = 2
survival_threshold = 0.2

[DefaultSpeciesSet]
compatibility_threshold = 3.0

[DefaultStagnation]
species_fitness_func = max
max_stagnation       = 20
species_elitism      = 2
"""

# Charger la config depuis la chaîne de caractères
config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                     neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     io.StringIO(config_str))

# 2. CHARGEMENT DE L'IA
try:
    with open('IA_stabilisatrice.pkl', 'rb') as f:
        IA = pickle.load(f)
    st.success("✅ IA chargée avec succès !")
except FileNotFoundError:
    st.error("❌ Fichier 'IA_stabilisatrice.pkl' introuvable sur GitHub.")
    st.stop()

# 3. INTERFACE DE TEST
tension = st.number_input("Tension d'entrée (V)", value=180)
if st.button("Stabiliser"):
    net = neat.nn.FeedForwardNetwork.create(IA, config)
    correction = net.activate((tension, 220.0))[0]
    st.write(f"Tension stabilisée : {tension + correction:.2f} V")
  
