#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <direct.h>
#include <omp.h>
#include "transformaciones.h"

#define NUM_HILOS 8

static unsigned int rd32(const unsigned char *p){
    return p[0] | (p[1] << 8) | (p[2] << 16) | ((unsigned)p[3] << 24);
}

int leer_imagen(const char *nombre, Imagen *img){
    FILE *f = fopen(nombre, "rb");
    if (!f){ printf("Error: no se pudo abrir %s\n", nombre); return 0; }

    unsigned char base[54];
    if (fread(base, 1, 54, f) != 54 || base[0] != 'B' || base[1] != 'M'){
        printf("Error: %s no es un BMP valido\n", nombre);
        fclose(f); return 0;
    }

    img->offset = rd32(base + 10);
    img->ancho  = (int)rd32(base + 18);
    long alto   = (int)rd32(base + 22);
    img->alto   = alto < 0 ? -alto : alto;
    int bits    = base[28] | (base[29] << 8);
    unsigned comp = rd32(base + 30);

    if ((bits != 24 && bits != 32) || (comp != 0 && comp != 3)){
        printf("Error: %s usa un formato no soportado (%d bpp, compresion %u)\n",
               nombre, bits, comp);
        fclose(f); return 0;
    }

    img->bpp    = bits / 8;
    img->stride = ((img->ancho * bits + 31) / 32) * 4;

    img->header = malloc(img->offset);
    rewind(f);
    if (fread(img->header, 1, img->offset, f) != (size_t)img->offset){
        free(img->header);
        fclose(f); return 0;
    }

    size_t total = (size_t)img->stride * img->alto;
    img->pix = malloc(total);
    if (!img->pix){
        free(img->header);
        fclose(f); return 0;
    }
    if (fread(img->pix, 1, total, f) != total){
        printf("Error: %s esta truncado\n", nombre);
        free(img->pix);
        free(img->header);
        fclose(f); return 0;
    }
    fclose(f);
    return 1;
}

void guardar_imagen(const char *nombre, const Imagen *img, const unsigned char *pix){
    FILE *f = fopen(nombre, "wb");
    if (!f){ printf("Error: no se pudo crear %s\n", nombre); return; }
    fwrite(img->header, 1, img->offset, f);
    fwrite(pix, 1, (size_t)img->stride * img->alto, f);
    fclose(f);
}

void liberar_imagen(Imagen *img){
    if (!img) return;
    if (img->header){
        free(img->header);
        img->header = NULL;
    }
    if (img->pix){
        free(img->pix);
        img->pix = NULL;
    }
}

static inline unsigned char gris(const unsigned char *p){
    return (unsigned char)(0.21f * p[2] + 0.72f * p[1] + 0.07f * p[0]);
}

static inline long clamp_l(long v, long lo, long hi){
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline const unsigned char* pix_en(const Imagen *img, const unsigned char *src,
                                          long x, long y){
    x = clamp_l(x, 0, img->ancho - 1);
    y = clamp_l(y, 0, img->alto - 1);
    return src + y * img->stride + x * img->bpp;
}

static inline void copiar_padding(const Imagen *img, const unsigned char *src,
                                  unsigned char *dst, long y){
    long usado = img->ancho * img->bpp;
    memcpy(dst + y*img->stride + usado, src + y*img->stride + usado, img->stride - usado);
}

void inv_hor_color(const Imagen *img, const unsigned char *src, unsigned char *dst){
    #pragma omp parallel for
    for (long y = 0; y < img->alto; y++){
        for (long x = 0; x < img->ancho; x++){
            const unsigned char *s = src + y*img->stride + (img->ancho-1-x)*img->bpp;
            unsigned char *d = dst + y*img->stride + x*img->bpp;
            memcpy(d, s, img->bpp);
        }
        copiar_padding(img, src, dst, y);
    }
}

void inv_hor_bn(const Imagen *img, const unsigned char *src, unsigned char *dst){
    #pragma omp parallel for
    for (long y = 0; y < img->alto; y++){
        for (long x = 0; x < img->ancho; x++){
            const unsigned char *s = src + y*img->stride + (img->ancho-1-x)*img->bpp;
            unsigned char *d = dst + y*img->stride + x*img->bpp;
            unsigned char g = gris(s);
            d[0] = d[1] = d[2] = g;
            if (img->bpp == 4) d[3] = s[3];
        }
        copiar_padding(img, src, dst, y);
    }
}

void inv_ver_color(const Imagen *img, const unsigned char *src, unsigned char *dst){
    #pragma omp parallel for
    for (long y = 0; y < img->alto; y++){
        memcpy(dst + y*img->stride, src + (img->alto-1-y)*img->stride, img->stride);
    }
}

void inv_ver_bn(const Imagen *img, const unsigned char *src, unsigned char *dst){
    #pragma omp parallel for
    for (long y = 0; y < img->alto; y++){
        const unsigned char *fila_s = src + (img->alto-1-y)*img->stride;
        unsigned char *fila_d = dst + y*img->stride;
        for (long x = 0; x < img->ancho; x++){
            const unsigned char *s = fila_s + x*img->bpp;
            unsigned char *d = fila_d + x*img->bpp;
            unsigned char g = gris(s);
            d[0] = d[1] = d[2] = g;
            if (img->bpp == 4) d[3] = s[3];
        }
        copiar_padding(img, src, dst, y);
    }
}

void blur_color(const Imagen *img, const unsigned char *src, unsigned char *dst, int kernel) {
    if (kernel < 1) kernel = 1;
    int r = kernel / 2;
    long ancho = img->ancho;
    long alto = img->alto;
    long stride = img->stride;
    int bpp = img->bpp;

    #pragma omp parallel for schedule(static)
    for (long y = 0; y < alto; y++) {
        for (long x = 0; x < ancho; x++) {
            long sum_b = 0, sum_g = 0, sum_r = 0;
            long cont = 0;

            long y_ini = (y - r < 0) ? 0 : y - r;
            long y_fin = (y + r >= alto) ? alto - 1 : y + r;
            long x_ini = (x - r < 0) ? 0 : x - r;
            long x_fin = (x + r >= ancho) ? ancho - 1 : x + r;

            for (long ky = y_ini; ky <= y_fin; ky++) {
                const unsigned char *fila = src + ky * stride;
                for (long kx = x_ini; kx <= x_fin; kx++) {
                    long idx = kx * bpp;
                    sum_b += fila[idx];
                    sum_g += fila[idx + 1];
                    sum_r += fila[idx + 2];
                    cont++;
                }
            }

            long dst_idx = y * stride + x * bpp;
            dst[dst_idx]     = (unsigned char)(sum_b / cont);
            dst[dst_idx + 1] = (unsigned char)(sum_g / cont);
            dst[dst_idx + 2] = (unsigned char)(sum_r / cont);
            if (bpp == 4) dst[dst_idx + 3] = src[dst_idx + 3];
        }
        copiar_padding(img, src, dst, y);
    }
}

void blur_bn(const Imagen *img, const unsigned char *src, unsigned char *dst, int kernel) {
    if (kernel < 1) kernel = 1;
    int r = kernel / 2;
    long ancho = img->ancho;
    long alto = img->alto;
    long stride = img->stride;
    int bpp = img->bpp;

    #pragma omp parallel for schedule(static)
    for (long y = 0; y < alto; y++) {
        for (long x = 0; x < ancho; x++) {
            long sum_gris = 0;
            long cont = 0;

            long y_ini = (y - r < 0) ? 0 : y - r;
            long y_fin = (y + r >= alto) ? alto - 1 : y + r;
            long x_ini = (x - r < 0) ? 0 : x - r;
            long x_fin = (x + r >= ancho) ? ancho - 1 : x + r;

            for (long ky = y_ini; ky <= y_fin; ky++) {
                const unsigned char *fila = src + ky * stride;
                for (long kx = x_ini; kx <= x_fin; kx++) {
                    long idx = kx * bpp;
                    int val_gris = (int)(0.114 * fila[idx] + 0.587 * fila[idx + 1] + 0.299 * fila[idx + 2]);
                    sum_gris += val_gris;
                    cont++;
                }
            }

            unsigned char val = (unsigned char)(sum_gris / cont);
            long dst_idx = y * stride + x * bpp;
            dst[dst_idx]     = val;
            dst[dst_idx + 1] = val;
            dst[dst_idx + 2] = val;
            if (bpp == 4) dst[dst_idx + 3] = src[dst_idx + 3];
        }
        copiar_padding(img, src, dst, y);
    }
}

void borde_dx(const Imagen *img, const unsigned char *src, unsigned char *dst){
    #pragma omp parallel for
    for (long y = 0; y < img->alto; y++){
        for (long x = 0; x < img->ancho; x++){
            int gx =
                - gris(pix_en(img, src, x-1, y-1)) + gris(pix_en(img, src, x+1, y-1))
                - 2*gris(pix_en(img, src, x-1, y  )) + 2*gris(pix_en(img, src, x+1, y  ))
                - gris(pix_en(img, src, x-1, y+1)) + gris(pix_en(img, src, x+1, y+1));
            int m = gx < 0 ? -gx : gx;
            unsigned char g = m > 255 ? 255 : (unsigned char)m;
            unsigned char *d = dst + y*img->stride + x*img->bpp;
            d[0] = d[1] = d[2] = g;
            if (img->bpp == 4) d[3] = src[y*img->stride + x*img->bpp + 3];
        }
        copiar_padding(img, src, dst, y);
    }
}

void borde_dy(const Imagen *img, const unsigned char *src, unsigned char *dst){
    #pragma omp parallel for
    for (long y = 0; y < img->alto; y++){
        for (long x = 0; x < img->ancho; x++){
            int gy =
                - gris(pix_en(img, src, x-1, y-1)) - 2*gris(pix_en(img, src, x, y-1)) - gris(pix_en(img, src, x+1, y-1))
                + gris(pix_en(img, src, x-1, y+1)) + 2*gris(pix_en(img, src, x, y+1)) + gris(pix_en(img, src, x+1, y+1));
            int m = gy < 0 ? -gy : gy;
            unsigned char g = m > 255 ? 255 : (unsigned char)m;
            unsigned char *d = dst + y*img->stride + x*img->bpp;
            d[0] = d[1] = d[2] = g;
            if (img->bpp == 4) d[3] = src[y*img->stride + x*img->bpp + 3];
        }
        copiar_padding(img, src, dst, y);
    }
}

typedef void (*Transformacion)(const Imagen*, const unsigned char*, unsigned char*);

static void blur_color_default(const Imagen *img, const unsigned char *src, unsigned char *dst) {
    blur_color(img, src, dst, 27);
}

static void blur_bn_default(const Imagen *img, const unsigned char *src, unsigned char *dst) {
    blur_bn(img, src, dst, 27);
}

#ifndef BUILD_LIB
int main() {
    omp_set_dynamic(0);
    omp_set_num_threads(NUM_HILOS);

    const int num_images = 10;
    const int NUM_T = 8;
    Imagen img[10];
    unsigned char *dest[10];

    const char *nombres[8] = { "inv_hor_color", "inv_hor_bn", "inv_ver_color", "inv_ver_bn",
                               "blur_color", "blur_bn", "borde_dx", "borde_dy" };
    Transformacion funcs[8] = { inv_hor_color, inv_hor_bn, inv_ver_color, inv_ver_bn,
                                blur_color_default, blur_bn_default, borde_dx, borde_dy };

    _mkdir("resultados_transformaciones");
    for (int t = 0; t < NUM_T; t++) {
        char dir[150];
        sprintf(dir, "resultados_transformaciones/%s", nombres[t]);
        _mkdir(dir);
    }

    for (int i = 0; i < num_images; i++) {
        char filepath[100];
        sprintf(filepath, "imagenes/img%d.bmp", i + 1);
        if (!leer_imagen(filepath, &img[i])) {
            printf("Fallo al cargar %s. Verifica que existan las 10 imagenes.\n", filepath);
            return 1;
        }
        dest[i] = malloc((size_t)img[i].stride * img[i].alto);
    }

    printf("Imagenes cargadas exitosamente.\n");
    printf("Hilos configurados: %d (de %d disponibles)\n\n",
           omp_get_max_threads(), omp_get_num_procs());

    double wall_total = 0.0;

    for (int t = 0; t < NUM_T; t++) {
        double t0 = omp_get_wtime();

        // 1. Procesar las 10 imagenes
        for (int n = 0; n < num_images; n++) {
            funcs[t](&img[n], img[n].pix, dest[n]);
        }

        double t1 = omp_get_wtime();

        // 2. Guardar resultados en disco
        #pragma omp parallel for
        for (int n = 0; n < num_images; n++) {
            char outpath[200];
            sprintf(outpath, "resultados_transformaciones/%s/img%d.bmp", nombres[t], n + 1);
            guardar_imagen(outpath, &img[n], dest[n]);
        }

        double dt_wall = t1 - t0;
        wall_total += dt_wall;

        printf("%d. %-14s: %7.4f s\n", t + 1, nombres[t], dt_wall);
    }

    printf("\nTiempo total de procesamiento: %.4f s\n", wall_total);

    for (int i = 0; i < num_images; i++) {
        liberar_imagen(&img[i]);
        free(dest[i]);
    }

    printf("Proceso finalizado. Resultados en 'resultados_transformaciones/'\n");
    return 0;
}
#endif

int obtener_hilos_configurados(void) {
    omp_set_dynamic(0);
    omp_set_num_threads(NUM_HILOS);
    return NUM_HILOS;
}
