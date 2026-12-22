# En progreso:


### Helpers:

- count_campaigns.py: para contar cuantas campañas y configuraciones
- nn_accuracy.py: Para calcular el accuracy de las redes.
- p_sdc.py: Para calcular algunos porcentajes de fallas de las redes.
- ?


### NN decode plaintext:

-  nn_decode_sign.py: Para saber como se comprota el plaintext con el logit correcto al corromperlo. Prueba que depende de la semilla
'''
python3 nn_decode_sign.py --plot 1 0
'''

- nn_decode_per_seed.py: Para saber el procentaje de clasificacion correcta en NN, cuanto se toca el plaintext que tiene el logit correcto. Sabemos que depende de la semilla
'''
python3 nn_decode_per_seed.py
'''


### OpenFHE detector

- detector_dump.py: Para generar un csv con los datos de las campañas en cuestion.
- detector_threshold.py: 
