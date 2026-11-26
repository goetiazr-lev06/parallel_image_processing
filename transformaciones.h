#ifndef TRANSFORMACIONES_H
#define TRANSFORMACIONES_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef struct {
    long ancho, alto;
    int  bpp;            // bytes por píxel (3 o 4)
    long stride;         // bytes por fila, incluyendo padding
    long offset;         // tamaño del encabezado = inicio de los píxeles
    unsigned char *header;
    unsigned char *pix;  // stride * alto bytes
} Imagen;

int  leer_imagen(const char *nombre, Imagen *img);
void guardar_imagen(const char *nombre, const Imagen *img, const unsigned char *pix);
void liberar_imagen(Imagen *img);

void inv_hor_color(const Imagen *img, const unsigned char *src, unsigned char *dst);
void inv_hor_bn   (const Imagen *img, const unsigned char *src, unsigned char *dst);
void inv_ver_color(const Imagen *img, const unsigned char *src, unsigned char *dst);
void inv_ver_bn   (const Imagen *img, const unsigned char *src, unsigned char *dst);

void blur_color(const Imagen *img, const unsigned char *src, unsigned char *dst, int kernel);
void blur_bn(const Imagen *img, const unsigned char *src, unsigned char *dst, int kernel);
int obtener_hilos_configurados(void);
void borde_dx  (const Imagen *img, const unsigned char *src, unsigned char *dst);
void borde_dy  (const Imagen *img, const unsigned char *src, unsigned char *dst);

double tiempo_cpu_total(void);

#endif
