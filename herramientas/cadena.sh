#!/bin/bash
# Todo lo que sigue a la corrida 1, en orden. Cada paso escribe su log en runs/.
# Prueba (fase 9) va antes de las ablaciones y solo si los umbrales salieron de validacion sin error.
cd "$(dirname "$0")/.."
while pgrep -f "nombre fase1_maestro" > /dev/null; do sleep 30; done
python -m entrenamiento.entrenar --nombre fase2_ajuste --fuentes mezcla --desde runs/fase1_maestro/mejor.pt --lr 1e-4 --minutos 45 > runs/fase2_ajuste.log 2>&1 &&
python -m evaluacion.validacion --pesos runs/fase1_maestro/mejor.pt > runs/val_fase1.log 2>&1 &&
python -m evaluacion.validacion --pesos runs/fase2_ajuste/mejor.pt --guardar-umbrales > runs/val_fase2.log 2>&1 &&
python -m evaluacion.evaluacion_final --pesos runs/fase2_ajuste/mejor.pt > runs/final.log 2>&1 &&
zip -qr /content/runs_principal.zip runs config -x 'runs/*/checkpoint.pt' -x 'runs/*/*.pt' &&
echo PRINCIPAL_OK > runs/cadena.estado
for args in "abl_base --desde runs/fase1_maestro/mejor.pt --lr 1e-4" \
            "abl_binarias --desde runs/fase1_maestro/mejor.pt --lr 1e-4 --set etiquetas_suaves=false" \
            "abl_hd_cero" \
            "abl_sin_hd_cero --set hd_conv=false"; do
  n=${args%% *}
  python -m entrenamiento.entrenar --nombre $args --fuentes mezcla --minutos 25 > runs/$n.log 2>&1
  python -m evaluacion.validacion --pesos runs/$n/mejor.pt > runs/val_$n.log 2>&1
done
zip -qr /content/runs_todo.zip runs config -x 'runs/*/checkpoint.pt' -x 'runs/*/*.pt'
echo TODO_OK >> runs/cadena.estado
