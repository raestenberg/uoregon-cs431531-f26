#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <omp.h>
#include "main.h"

#define MAX_FILENAME 256
#define MAX_NUM_LENGTH 100
#define MAX_ITER 100

#define NUM_TIMERS       8
#define LOAD_TIME        0
#define CONVERT_TIME     1
#define LOCK_INIT_TIME   2
#define SPMV_COO_TIME    3
#define SPMV_CSR_TIME    4
#define SPMV_COO_SER     5
#define SPMV_CSR_SER     6
#define STORE_TIME       7


int main(int argc, char** argv)
{
    // program info
    usage(argc, argv);


    // Initialize timess
    double timer[NUM_TIMERS];
    uint64_t t0;
    for(unsigned int i = 0; i < NUM_TIMERS; i++) {
        timer[i] = 0.0;
    }
    InitTSC();


    // Read the sparse matrix file name
    char matrixName[MAX_FILENAME];
    strcpy(matrixName, argv[1]);
    int is_symmetric = 0;
    read_info(matrixName, &is_symmetric);


    // Read the sparse matrix and store it in row_ind, col_ind, and val,
    // also known as co-ordinate format (COO).
    int ret;
    MM_typecode matcode;
    int m;
    int n;
    int nnz;
    int *row_ind;
    int *col_ind;
    double *val;


    // load and expand sparse matrix from file (if symmetric)
    fprintf(stdout, "Matrix file name: %s ... ", matrixName);
    t0 = ReadTSC();
    ret = mm_read_mtx_crd(matrixName, &m, &n, &nnz, &row_ind, &col_ind, &val, 
                          &matcode);
    check_mm_ret(ret);
    if(is_symmetric) {
        expand_symmetry(m, n, &nnz, &row_ind, &col_ind, &val);
    }
    timer[LOAD_TIME] += ElapsedTime(ReadTSC() - t0);

    
    // Convert co-ordinate format to CSR format
    fprintf(stdout, "Converting COO to CSR...");
    unsigned int* csr_row_ptr = NULL; 
    unsigned int* csr_col_ind = NULL;  
    double* csr_vals = NULL; 
    t0 = ReadTSC();
    // IMPLEMENT THIS FUNCTION - MAKE SURE IT'S PARALLELIZED
    convert_coo_to_csr(row_ind, col_ind, val, m, n, nnz,
                       &csr_row_ptr, &csr_col_ind, &csr_vals);
    timer[CONVERT_TIME] += ElapsedTime(ReadTSC() - t0);
    fprintf(stdout, "done\n");


    // Load the input vector file
    char vectorName[MAX_FILENAME];
    strcpy(vectorName, argv[2]);
    fprintf(stdout, "Vector file name: %s ... ", vectorName);
    double* vector_x;
    unsigned int vector_size;
    t0 = ReadTSC();
    read_vector(vectorName, &vector_x, &vector_size);
    timer[LOAD_TIME] += ElapsedTime(ReadTSC() - t0);
    assert(n == vector_size);
    fprintf(stdout, "file loaded\n");


    // Calculate COO SpMV
    // first set up some locks
    t0 = ReadTSC();
    omp_lock_t* writelock; 
    init_locks(&writelock, m);
    timer[LOCK_INIT_TIME] += ElapsedTime(ReadTSC() - t0);

    double *res_coo = (double*) malloc(sizeof(double) * m);;
    assert(res_coo);
    fprintf(stdout, "Calculating COO SpMV ... ");
    t0 = ReadTSC();
    for(unsigned int i = 0; i < MAX_ITER; i++) {
        // IMPLEMENT THIS FUNCTION - MAKE SURE IT'S PARALLELIZED 
        spmv_coo(row_ind, col_ind, val, m, n, nnz, vector_x, res_coo, 
                 writelock);
    }
    timer[SPMV_COO_TIME] += ElapsedTime(ReadTSC() - t0);
    fprintf(stdout, "done\n");



    // Calculate CSR SpMV
    double *res_csr = (double*) malloc(sizeof(double) * m);;
    assert(res_csr);
    fprintf(stdout, "Calculating CSR SpMV ... ");
    t0 = ReadTSC();
    for(unsigned int i = 0; i < MAX_ITER; i++) {
        // IMPLEMENT THIS FUNCTION - MAKE SURE IT'S PARALLELIZED 
        spmv(csr_row_ptr, csr_col_ind, csr_vals, m, n, nnz, vector_x, res_csr);
    }
    timer[SPMV_CSR_TIME] += ElapsedTime(ReadTSC() - t0);
    fprintf(stdout, "done\n");



	// Calculate COO SpMV in serial
    double *res_coo_ser = (double*) malloc(sizeof(double) * m);;
    assert(res_coo_ser);
    fprintf(stdout, "Calculating COO SpMV serial ... ");
    t0 = ReadTSC();
    for(unsigned int i = 0; i < MAX_ITER; i++) {
        // IMPLEMENT THIS FUNCTION 
        spmv_coo_ser(row_ind, col_ind, val, m, n, nnz, vector_x, res_coo_ser);
    }
    timer[SPMV_COO_SER] += ElapsedTime(ReadTSC() - t0);
    fprintf(stdout, "done\n");



    // Calculate CSR SpMV in serial
    double *res_csr_ser = (double*) malloc(sizeof(double) * m);;
    assert(res_csr_ser);
    fprintf(stdout, "Calculating CSR SpMV ... ");
    t0 = ReadTSC();
    for(unsigned int i = 0; i < MAX_ITER; i++) {
        // IMPLEMENT THIS FUNCTION - MAKE SURE IT'S PARALLELIZED 
        spmv_ser(csr_row_ptr, csr_col_ind, csr_vals, m, n, nnz, vector_x, 
                 res_csr_ser);
    }
    timer[SPMV_CSR_SER] += ElapsedTime(ReadTSC() - t0);
    fprintf(stdout, "done\n");



    // Store the calculated vector in a file, one element per line.
    char resName[MAX_FILENAME];
    strcpy(resName, argv[3]); 
    fprintf(stdout, "Result file name: %s ... ", resName);
    t0 = ReadTSC();
    store_result(resName, res_csr, m);
    // store_result(resName, res_coo, m);
    timer[STORE_TIME] += ElapsedTime(ReadTSC() - t0);
    fprintf(stdout, "file saved\n");


    // print timer
    print_time(timer);


    // Free memory
    free(csr_row_ptr);
    free(csr_col_ind);
    free(csr_vals);
    free(vector_x);
    free(res_coo);
    free(res_csr);
    free(res_coo_ser);
    free(res_csr_ser);
    free(row_ind);
    free(col_ind);
    free(val);
    destroy_locks(writelock, m);

    return 0;
}


/* This function checks the number of input parameters to the program to make 
   sure it is correct. If the number of input parameters is incorrect, it 
   prints out a message on how to properly use the program.
   input parameters:
       int    argc
       char** argv 
   return parameters:
       none
 */
void usage(int argc, char** argv)
{
    if(argc < 4) {
        fprintf(stderr, "usage: %s <matrix> <vector> <result>\n", argv[0]);
        exit(EXIT_FAILURE);
    } 
}

/* This function prints out information about a sparse matrix
   input parameters:
       char*       fileName    name of the sparse matrix file
       MM_typecode matcode     matrix information
       int         m           # of rows
       int         n           # of columns
       int         nnz         # of non-zeros
   return paramters:
       none
 */
void print_matrix_info(char* fileName, MM_typecode matcode, 
                       int m, int n, int nnz)
{
    fprintf(stdout, "-----------------------------------------------------\n");
    fprintf(stdout, "Matrix name:     %s\n", fileName);
    fprintf(stdout, "Matrix size:     %d x %d => %d\n", m, n, nnz);
    fprintf(stdout, "-----------------------------------------------------\n");
    fprintf(stdout, "Is matrix:       %d\n", mm_is_matrix(matcode));
    fprintf(stdout, "Is sparse:       %d\n", mm_is_sparse(matcode));
    fprintf(stdout, "-----------------------------------------------------\n");
    fprintf(stdout, "Is complex:      %d\n", mm_is_complex(matcode));
    fprintf(stdout, "Is real:         %d\n", mm_is_real(matcode));
    fprintf(stdout, "Is integer:      %d\n", mm_is_integer(matcode));
    fprintf(stdout, "Is pattern only: %d\n", mm_is_pattern(matcode));
    fprintf(stdout, "-----------------------------------------------------\n");
    fprintf(stdout, "Is general:      %d\n", mm_is_general(matcode));
    fprintf(stdout, "Is symmetric:    %d\n", mm_is_symmetric(matcode));
    fprintf(stdout, "Is skewed:       %d\n", mm_is_skew(matcode));
    fprintf(stdout, "Is hermitian:    %d\n", mm_is_hermitian(matcode));
    fprintf(stdout, "-----------------------------------------------------\n");

}


/* This function checks the return value from the matrix read function, 
   mm_read_mtx_crd(), and provides descriptive information.
   input parameters:
       int ret    return value from the mm_read_mtx_crd() function
   return paramters:
       none
 */
void check_mm_ret(int ret)
{
    switch(ret)
    {
        case MM_COULD_NOT_READ_FILE:
            fprintf(stderr, "Error reading file.\n");
            exit(EXIT_FAILURE);
            break;
        case MM_PREMATURE_EOF:
            fprintf(stderr, "Premature EOF (not enough values in a line).\n");
            exit(EXIT_FAILURE);
            break;
        case MM_NOT_MTX:
            fprintf(stderr, "Not Matrix Market format.\n");
            exit(EXIT_FAILURE);
            break;
        case MM_NO_HEADER:
            fprintf(stderr, "No header information.\n");
            exit(EXIT_FAILURE);
            break;
        case MM_UNSUPPORTED_TYPE:
            fprintf(stderr, "Unsupported type (not a matrix).\n");
            exit(EXIT_FAILURE);
            break;
        case MM_LINE_TOO_LONG:
            fprintf(stderr, "Too many values in a line.\n");
            exit(EXIT_FAILURE);
            break;
        case MM_COULD_NOT_WRITE_FILE:
            fprintf(stderr, "Error writing to a file.\n");
            exit(EXIT_FAILURE);
            break;
        case 0:
            fprintf(stdout, "file loaded.\n");
            break;
        default:
            fprintf(stdout, "Error - should not be here.\n");
            exit(EXIT_FAILURE);
            break;

    }
}

/* This function reads information about a sparse matrix using the 
   mm_read_banner() function and printsout information using the
   print_matrix_info() function.
   input parameters:
       char*       fileName    name of the sparse matrix file
   return paramters:
       none
 */
void read_info(char* fileName, int* is_sym)
{
    FILE* fp;
    MM_typecode matcode;
    int m;
    int n;
    int nnz;

    if((fp = fopen(fileName, "r")) == NULL) {
        fprintf(stderr, "Error opening file: %s\n", fileName);
        exit(EXIT_FAILURE);
    }

    if(mm_read_banner(fp, &matcode) != 0)
    {
        fprintf(stderr, "Error processing Matrix Market banner.\n");
        exit(EXIT_FAILURE);
    } 

    if(mm_read_mtx_crd_size(fp, &m, &n, &nnz) != 0) {
        fprintf(stderr, "Error reading size.\n");
        exit(EXIT_FAILURE);
    }

    print_matrix_info(fileName, matcode, m, n, nnz);
    *is_sym = mm_is_symmetric(matcode);

    fclose(fp);
}

/* This function converts a sparse matrix stored in COO format to CSR format.
   input parameters:
       int*	row_ind		list or row indices (per non-zero)
       int*	col_ind		list or col indices (per non-zero)
       double*	val		list or values  (per non-zero)
       int	m		# of rows
       int	n		# of columns
       int	n		# of non-zeros
   output parameters:
       unsigned int** 	csr_row_ptr	pointer to row pointers (per row)
       unsigned int** 	csr_col_ind	pointer to column indices (per non-zero)
       double** 	csr_vals	pointer to values (per non-zero)
   return paramters:
       none
 */
void convert_coo_to_csr(int* row_ind, int* col_ind, double* val, 
                        int m, int n, int nnz,
                        unsigned int** csr_row_ptr, unsigned int** csr_col_ind,
                        double** csr_vals)

{
    // split nonzeros across threads
    for(int i = 0; i < nnz; i++) {
        row_ind[i] = row_ind[i] - 1;  
        col_ind[i] = col_ind[i] - 1;  
    }

    // make  3 csr arrays 
    // row start
    unsigned int* ptr = (unsigned int*) malloc(sizeof(unsigned int) * (m + 1)); 
    unsigned int* cols = (unsigned int*) malloc(sizeof(unsigned int) * nnz);    
    double* vals = (double*) malloc(sizeof(double) * nnz);    

        // count nonzeros per row 
    unsigned int* count = (unsigned int*) calloc(m, sizeof(unsigned int));  

    #pragma omp parallel for   
    for(int i = 0; i < nnz; i++) {
        #pragma omp atomic  
        count[row_ind[i]]++; 
    }

    // turn counts into running totals
    unsigned int* temp = (unsigned int*) malloc(sizeof(unsigned int) * m);   
    unsigned int* in = count;
    unsigned int* out = temp;  
    for(int d = 1; d < m; d = d * 2) {  
        #pragma omp parallel for 
        for(int i = 0; i < m; i++) {
            if(i >= d) {
                out[i] = in[i] + in[i - d];  
            } else {
                out[i] = in[i];   
            }
        }
        unsigned int* t = in;  
        in = out;
        out = t;
    }

    // fill ptr from  running totals
    ptr[0] = 0;   
    #pragma omp parallel for   
    for(int i = 0; i < m; i++) {
        ptr[i + 1] = in[i];  
    }

    // drop each nonzero into row's slot 
    unsigned int* next = (unsigned int*) malloc(sizeof(unsigned int) * m);  
    for(int i = 0; i < m; i++) {
        next[i] = ptr[i];  
    }
    for(int i = 0; i < nnz; i++) {
        int row = row_ind[i];       
        unsigned int spot = next[row];  
        cols[spot] = col_ind[i];    
        vals[spot] = val[i];  
        next[row]++;      
    }

    // clean up and give result
    free(count); 
    free(temp);
    free(next);
    *csr_row_ptr = ptr;   
    *csr_col_ind = cols;   
    *csr_vals = vals;   
}

/* Reads in a vector from file.
   input parameters:
       char*	fileName	name of the file containing the vector
   output parameters:
       double**	vector		pointer to the vector
       int*	vecSize 	pointer to # elements in the vector
   return parameters:
       none
 */
void read_vector(char* fileName, double** vector, int* vecSize)
{
    FILE* fp = fopen(fileName, "r");
    assert(fp);
    char line[MAX_NUM_LENGTH];    
    fgets(line, MAX_NUM_LENGTH, fp);
    fclose(fp);

    unsigned int vector_size = atoi(line);
    double* vector_ = (double*) malloc(sizeof(double) * vector_size);

    fp = fopen(fileName, "r");
    assert(fp); 
    // first read the first line to get the # elements
    fgets(line, MAX_NUM_LENGTH, fp);

    unsigned int index = 0;
    while(fgets(line, MAX_NUM_LENGTH, fp) != NULL) {
        vector_[index] = atof(line); 
        index++;
    }

    fclose(fp);
    assert(index == vector_size);

    *vector = vector_;
    *vecSize = vector_size;
}

void spmv_coo(unsigned int* row_ind, unsigned int* col_ind, double* vals, 
              int m, int n, int nnz, double* vector_x, double *res, 
              omp_lock_t* writelock)
{
    // wipe answer to 0 so old runs don't pile up
    for(int i = 0; i < m; i++) {
        res[i] = 0.0;
    }

    // go through every nonzero, split across threads
    #pragma omp parallel for
    for(int i = 0; i < nnz; i++) {
        int row = row_ind[i];   // which row it's in
        int col = col_ind[i];   // which column it's in
        omp_set_lock(&writelock[row]);     // grab this row's lock so nobody else writes to it right now
        res[row] += vals[i] * vector_x[col];   // value times matching x entry, add it on
        omp_unset_lock(&writelock[row]);   // let go so other threads can use this row
    }
}



void spmv(unsigned int* csr_row_ptr, unsigned int* csr_col_ind, 
          double* csr_vals, int m, int n, int nnz, 
          double* vector_x, double *res)
{
    // have rows split across threads
    #pragma omp parallel for  
    for(int row = 0; row < m; row++) {
        // running total for the row 
        double sum = 0.0; 
        // go through the row's nonzeros
        for(unsigned int j = csr_row_ptr[row]; j < csr_row_ptr[row + 1]; j++) {
            sum += csr_vals[j] * vector_x[csr_col_ind[j]];  
        }
        res[row] = sum;  
    }
}

/* SpMV function for COO stored sparse matrix
 */
void spmv_coo_ser(unsigned int* row_ind, unsigned int* col_ind, double* vals, 
                  int m, int n, int nnz, double* vector_x, double *res)
{
    // loop through all rows of answer 
    for(int i = 0; i < m; i++) {
        // put it back to 0 so runs dont pile
        res[i] = 0.0;  
    }

    // loop through every nonzero in matrix
    for(int i = 0; i < nnz; i++) {
        int row = row_ind[i];  
        int col = col_ind[i];  
        res[row] += vals[i] * vector_x[col];  
    }
}


void spmv_ser(unsigned int* csr_row_ptr, unsigned int* csr_col_ind, 
              double* csr_vals, int m, int n, int nnz, 
              double* vector_x, double *res)
{
    // go through every row
    for(int row = 0; row < m; row++) {
        double sum = 0.0;  
        // go through row's nonzeros 
        for(unsigned int j = csr_row_ptr[row]; j < csr_row_ptr[row + 1]; j++) {
            sum += csr_vals[j] * vector_x[csr_col_ind[j]]; 
        }
        res[row] = sum;  
    }
}

/* Save result vector in a file
 */
void store_result(char *fileName, double* res, int m)
{
    FILE* fp = fopen(fileName, "w");
    assert(fp);

    fprintf(fp, "%d\n", m);
    for(int i = 0; i < m; i++) {
        fprintf(fp, "%0.10f\n", res[i]);
    }

    fclose(fp);
}

/* Print timing information 
 */
void print_time(double timer[])
{
    fprintf(stdout, "Module\t\tTime\n");
    fprintf(stdout, "Load\t\t");
    fprintf(stdout, "%f\n", timer[LOAD_TIME]);
    fprintf(stdout, "Convert\t\t");
    fprintf(stdout, "%f\n", timer[CONVERT_TIME]);
    fprintf(stdout, "Lock Init\t");
    fprintf(stdout, "%f\n", timer[LOCK_INIT_TIME]);
    fprintf(stdout, "COO SpMV\t");
    fprintf(stdout, "%f\n", timer[SPMV_COO_TIME]);
    fprintf(stdout, "CSR SpMV\t");
    fprintf(stdout, "%f\n", timer[SPMV_CSR_TIME]);
    fprintf(stdout, "COO SpMV Serial\t");
    fprintf(stdout, "%f\n", timer[SPMV_COO_SER]);
    fprintf(stdout, "CSR SpMV Serial\t");
    fprintf(stdout, "%f\n", timer[SPMV_CSR_SER]);
    fprintf(stdout, "Store\t\t");
    fprintf(stdout, "%f\n", timer[STORE_TIME]);
}

void expand_symmetry(int m, int n, int* nnz_, int** row_ind, int** col_ind, 
                     double** val)
{
    fprintf(stdout, "Expanding symmetric matrix ... ");
    int nnz = *nnz_;

    // first, count off-diagonal non-zeros
    int not_diag = 0;
    for(int i = 0; i < nnz; i++) {
        if((*row_ind)[i] != (*col_ind)[i]) {
            not_diag++;
        }
    }

    int* _row_ind = (int*) malloc(sizeof(int) * (nnz + not_diag));
    assert(_row_ind);
    int* _col_ind = (int*) malloc(sizeof(int) * (nnz + not_diag));
    assert(_col_ind);
    double* _val = (double*) malloc(sizeof(double) * (nnz + not_diag));
    assert(_val);

    memcpy(_row_ind, *row_ind, sizeof(int) * nnz);
    memcpy(_col_ind, *col_ind, sizeof(int) * nnz);
    memcpy(_val, *val, sizeof(double) * nnz);
    int index = nnz;
    for(int i = 0; i < nnz; i++) {
        if((*row_ind)[i] != (*col_ind)[i]) {
            _row_ind[index] = (*col_ind)[i];
            _col_ind[index] = (*row_ind)[i];
            _val[index] = (*val)[i];
            index++;
        }
    }
    assert(index == (nnz + not_diag));

    free(*row_ind);
    free(*col_ind);
    free(*val);

    *row_ind = _row_ind;
    *col_ind = _col_ind;
    *val = _val;
    *nnz_ = nnz + not_diag;

    fprintf(stdout, "done\n");
    fprintf(stdout, "  Total # of non-zeros is %d\n", nnz + not_diag);
}

void init_locks(omp_lock_t** locks, int m)
{
    omp_lock_t* _locks = (omp_lock_t*) malloc(sizeof(omp_lock_t) * m);
    assert(_locks);
    for(int i = 0; i < m; i++) {
        omp_init_lock(&(_locks[i]));
    }
    *locks = _locks;
}

void destroy_locks(omp_lock_t* locks, int m)
{
    assert(locks);
    for(int i = 0; i < m; i++) {
        omp_destroy_lock(&(locks[i]));
    }
    free(locks);
}




