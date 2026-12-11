"""Exportacion del MP4: el unico paso de salida fuera de la red, porque es un codec.
Recibe los bloques de la etapa E y los escribe a ffmpeg uno por uno, con el audio original."""
import subprocess


def exportar_mp4(bloques, ruta_audio, ruta_mp4, ancho=1280, alto=720, fps=30):
    cmd = ['ffmpeg', '-loglevel', 'error', '-y',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{ancho}x{alto}', '-r', str(fps), '-i', '-',
           '-i', str(ruta_audio), '-map', '0:v', '-map', '1:a',
           '-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k',
           str(ruta_mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    for b in bloques:
        proc.stdin.write(b.tobytes())
        n += len(b)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError('ffmpeg fallo')
    return n
