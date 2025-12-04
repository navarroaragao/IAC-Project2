# ===========================================================
# Identificacao do grupo:  A33
#
# Membros [istID, primeiro + ultimo nome]
# 1. 113396, Leonor Guedes
# 2. 113402, Manuel Soares
# 3. 114838, Beatriz Ferreira
#
# ===========================================================
# Requisitos do enunciado que *nao* estao corretamente implementados:
# (indicar um por linha, ou responder "nenhum")
# - nenhum
#
# ===========================================================
# Top-5 das otimizacoes que a vossa solucao incorpora:
# (maximo 140 caracteres por cada otimizacao)
#
# 1. Correção eficiente de pesos: Processamento in-place com 
#    operações byte-a-byte (sb/lbu) evitando conversões desnecessárias
#
# 2. Leitura seletiva: Identificação automática de matrizes 
#    (m0/m1) para aplicar correção apenas onde necessário.
#
# 3. Gestão de memória: Alocação exata de buffers para cada 
#    matriz evitando desperdício (401408,5120,3136 bytes).
#
# 4. Pipeline eficiente: Chamadas encadeadas entre read_file,
#    matmul, relu e argmax sem transferências intermediárias.
#
# 5. Tratamento de erros minimalista: Códigos de erro 
#    específicos (36-42) com tratamento rápido via jumps.
#
# ===========================================================

.data

# ===========================================================
#Main data structures. These definitions cannot be changed.

h_m0: .word 128
w_m0: .word 784
m0: .zero 401408                #h_m0 * w_m0 * 4 bytes

h_m1: .word 10
w_m1: .word 128
m1: .zero 5120                  #h_m1 * w_m1 * 4 bytes

h_input: .word 784
w_input: .word 1
input: .zero 3136               #h_input * w_input * 4 bytes

h_h: .word 128
w_h: .word 1
h: .zero 512                    #h_h * w_h * 4 bytes

h_o: .word 10
w_o: .word 1
o: .zero 40                     #h_o * w_o * 4 bytes

# ===========================================================
# Here you can define any additional data structures that your program might need

path_m0:    .asciz "weight-matrices/m0.bin"
path_m1:    .asciz "weight-matrices/m1.bin"
path_input: .asciz "input-images/ascii-pgm/output8.pgm"

m0_total:    .zero 100352    #h_m0 * w_m0 bytes
m1_total:    .zero 1280    #h_m1 * w_m1 bytes
input_total:    .zero 796    #h_input + 12 (bytes iniciais do input)

# ===========================================================
.text
main:
    la a0, path_m0      # 1st arg: path to m0 matrix file
    la a1, path_m1      # 2nd arg: path to m1 matrix file
    la a2, path_input   # 3rd arg: path to input image file

    # Call classify function
    jal classify        # Result will be in a0

    # The classify function already prints the digit,
    # so we can just exit normally
    j exit


# ===========================================================
# FUNCTION: abs
#   Computes absolute value of the int stored at a0
# Arguments:
#   a0, a pointer to int
# Returns:
#   Nothing (modifies value in memory)
# ===========================================================

abs:
    lw t0, 0(a0)         # Load int value
    bge t0, zero, done   # If value >= 0, skip negation
    sub t0, x0, t0       # t0 = -t0
    sw t0, 0(a0)         # Store back to memory

done:
    jr ra                # Return to the caller


# ============================================================
# FUNCTION: relu
#   Applies ReLU on each element of the array (in-place)
# Arguments:
#   a0 = pointer to int array
#   a1 = array length
# Exceptions:
#   - If the length of the array is less than 1,
#     this function terminates the program with error code 36
# ============================================================
relu:
    ble a1, zero, error_36     # If the length of the array is less than 1
  
    lw t0, 0(a0)   
    li t1, 0                   # t1 = 0; first index

loop_relu:
    beq t1, a1, loop_end_relu  # if t1 == a1
  
    slli t2, t1, 2        # t2 = Number of bytes that are added to the base address to access the value of the next index
    add t3, a0, t2        # t3 = memory adress of the next element in the array
  
    lw t4, 0(t3)          # t4 = Value of the next index
    bge t4, zero, next    # if t4 >= 0, jump
    li t4, 0
    sw t4, 0(t3)

next:
    addi t1, t1, 1        # Index++
    j loop_relu

loop_end_relu:
    jr ra                 # Normal return


# =================================================================
# FUNCTION: Given an int array, return the index of the largest
#   element. If there are multiple, return the one
#   with the smallest index.
# Arguments:
#   a0 (int*) is the pointer to the start of the array
#   a1 (int)  is the number of elements in the array
# Returns:
#   a0 (int)  is the first index of the largest element
# Exceptions:
#   - If the length of the array is less than 1,
#     this function terminates the program with error code 37
# =================================================================
argmax:
    ble a1, zero, error_37      # If a1 <= 0, jump
    
    li t1, 0                    # t1 = current index
    lw t0, 0(a0)                # t0 = max value (initialize with first element)
    li t2, 0                    # t2 = index of max value

loop_argmax:
    slli t3, t1, 2              # t3 = byte offset (index * 4)
    add t4, a0, t3              # t4 = memory address of current element
    lw t5, 0(t4)                # t5 = value of current element

    blt t5, t0, next_index      # If t5 < current max, skip update
    
    mv t0, t5                   # Update max value
    mv t2, t1                   # Update index of max value
    
next_index:
    addi t1, t1, 1              # Increment index
    beq t1, a1, loop_end_arg    # If reached end of array, exit loop
    j loop_argmax               # Continue loop

loop_end_arg:
    mv a0, t2                   # Return index of max value in a0
    jr ra                       # Return to caller


# =======================================================
# FUNCTION: Dot product of 2 int arrays
# Arguments:
#   a0 (int*) - Pointer to the start of the first array (arr0)
#   a1 (int*) - Pointer to the start of the second array (arr1)
#   a2 (int)  - Number of elements in each array 
# Returns:
#   a0 (int)  - Result of the dot product between the two arrays
# Exceptions:
#   - If a2 < 1, exit with error code 38
# =======================================================
dotproduct:
    blez a2, error_38          # a2 <= 0, jump to exit_with_error
    
    li t0, 0                   # t0 = idx
    li t1, 0                   # t1 = res

arrayValues:
    slli t2, t0, 2
    
    add t3, t2, a1             # t3 = &arr0[i]
    lw t3, 0(t3)               # t3 = arr0[i]
 
    add t4, t2, a0             # &arr1[i]
    lw t4, 0(t4)               # arr1[i]
 
    mul t5, t3, t4
    add t1, t1, t5
    
    addi t0, t0, 1             # idx++
    
    blt t0, a2, arrayValues
    
    mv a0, t1                  # a0 = t1 (store final result)
    
    ret


# =======================================================
# FUNCTION: Matrix Multiplication of 2 integer matrices
#           d = matmul(m0, m1)
#
# Arguments:
#   a0 (int*)  - pointer to the start of m0     (matrix A)
#   a1 (int*)  - pointer to the start of m1     (matrix B)
#   a2 (int)   - number of rows in m0 (A)       [rows_A]
#   a3 (int)   - number of columns in m0 (A)    [cols_A]
#   a4 (int)   - number of rows in m1 (B)       [rows_B]
#   a5 (int)   - number of columns in m1 (B)    [cols_B]
#   a6 (int*)  - pointer to the start of d      (matrix C = A x B)
#
# Returns:
#   None (void); result is stored in memory pointed to by a6 (d)
#
# Exceptions:
#  - If the height or width of any of the matrices is less than 1, 
#    this function terminates the program with error core 39
#  - If the number of columns in matrix A is not equal to the number 
#    of rows in matrix B, it terminates with error code 40
# =======================================================
matmul:
    # save registers
    addi sp, sp, -36
    sw ra, 0(sp)
    sw s0, 4(sp)    # matrix A
    sw s1, 8(sp)    # matrix B
    sw s2, 12(sp)   # matrix C
    sw s3, 16(sp)   # rows_A
    sw s4, 20(sp)   # cols_A/rows_B
    sw s5, 24(sp)   # cols_B
    sw s6, 28(sp)   # index i
    sw s7, 32(sp)   # index j

    # save arguments
    mv s0, a0       
    mv s1, a1       
    mv s2, a6       
    mv s3, a2       
    mv s4, a3       
    mv s5, a5    

    # error checking
    li t0, 1
    blt s3, t0, error_39     # rows_A < 1
    blt s4, t0, error_39     # cols_A < 1
    blt a4, t0, error_39     # rows_B < 1
    blt s5, t0, error_39     # cols_B < 1
    bne s4, a4, error_40     # cols_A != rows_B

    # initialize row counter
    li s6, 0        # i = 0

row_loop:
    bge s6, s3, end_row_loop  # if i >= rows_A, exit
    li s7, 0                  # j = 0

col_loop:
    bge s7, s5, end_col_loop  # if j >= cols_B, next row

    # prepare for dot product
    # calculate address of row i in A: A + i*cols_A*4
    mul t0, s6, s4
    slli t0, t0, 2
    add a0, s0, t0      # a0 = base_address + byte_offset = &array[row][0]

    # Allocate space for column j of B
    slli t0, s4, 2      # m * 4 bytes
    addi sp, sp, -4     # extra word for safety
    sub sp, sp, t0
    mv t1, sp           # buffer address

    # Copy column j of B to buffer
    li t2, 0            # k = 0
copy_loop:
    bge t2, s4, end_copy
    mul t3, t2, s5      # k * cols_B
    add t3, t3, s7      
    slli t3, t3, 2      
    add t3, s1, t3      # address of B[k][j]
    lw t4, 0(t3)        # load B[k][j]
    slli t3, t2, 2      # k*4
    add t3, t1, t3      # buffer position
    sw t4, 0(t3)        # store in buffer
    addi t2, t2, 1    
    j copy_loop

end_copy:
    # Call dotproduct
    mv a1, t1           # column buffer
    mv a2, s4           # length = cols_A
    jal ra, dotproduct  # Call dotproduct

    mul t0, s6, s5      # i * cols_B
    add t0, t0, s7  
    slli t0, t0, 2  
    add t0, s2, t0      # address in C
    sw a0, 0(t0)        # store result in C[i][j]

    
    slli t0, s4, 2      # m * 4 bytes
    addi t0, t0, 4      # plus safety word
    add sp, sp, t0      # Free column buffer

    addi s7, s7, 1      # j++
    j col_loop

end_col_loop:
    addi s6, s6, 1      # i++
    j row_loop

end_row_loop:    
    # restore registers
    lw ra, 0(sp)
    lw s0, 4(sp)
    lw s1, 8(sp)
    lw s2, 12(sp)
    lw s3, 16(sp)
    lw s4, 20(sp)
    lw s5, 24(sp)
    lw s6, 28(sp)
    lw s7, 32(sp)
    addi sp, sp, 36
    ret

# =======================================================
# Function: read_file(char* filename, byte* buffer, int length)
# Input:
#   a0: pointer to null-terminated file name string
#   a1: pointer with destination buffer
#   a2: number of bytes to read
# Output:
#   a0: number of bytes read (return value from syscall)
# Exceptions:
#   - Error code 41 if error in the file descriptor
#   - Error code 42 If the length of the bytes to read is less than 1
# =======================================================
read_file:
    # Push
    addi sp, sp, -8
    sw ra, 0(sp)
    sw a1, 4(sp)     # Buffer pointer
    
    blez a2, error_42         # Fail if byte count <= 0 (error code 42)            
    
    # open file - syscall 1024
    li a7, 1024               
    li a1, 0                  # Read-only flag
    ecall
    
    bltz a0, error_41         # if open failed (error code 41)

    lw a1, 4(sp)     # Buffer pointer
    
    # read file - syscall 63             
    li a7, 63
    ecall
    
    # close file - syscall 57             
    li a7, 57              
    ecall

    lw ra, 0(sp)
    addi sp, sp, 8
    
    jr ra
    
    
# =======================================================
# Function: Subtracts 32 from each value (encoding correction) and
#           converts each 8-bit signed value into a 32-bit word
#     converts(byte* source, int* dest, int count)
#
# Input:
#   a0: pointer to source byte array (original data)
#   a1: pointer to destination int array (corrected 32-bit)
#   a2: number of elements (bytes) to convert
#
# Output:
#   None (result stored in memory pointed by a1)
# =======================================================

converts:
    li t0, 0                  # byte index = 0

converts_loop:    
    bge t0, a2, converts_end  # stop when t0 >= a2

    lb t1, 0(a0)              # load signed byte
    addi t1, t1, -32          # subtract 32 as correction  
    sw t1, 0(a1)              # store corrected value as word    
    
    addi t0, t0, 1            # increment index
    addi a0, a0, 1            # move input pointer
    addi a1, a1, 4            # move output pointer (word-aligned)

    j converts_loop

converts_end:
    jr ra
    
# =======================================================
# Function: Skips the 12-byte header of the PGM format and 
#           converts 8-bit pixel values into 32-bit integers
#       input_no_header(byte* source, int* dest, int count)
#
# Input:
#   a0: pointer to input buffer (PGM file, including header)
#   a1: pointer to destination buffer (for pixel values)
#   a2: number of pixels to convert (e.g., 784 for 28x28 image)
#
# Output:
#   None (pixels are stored as 32-bit ints at dest)
# =======================================================

input_no_header:
    li t0, 0
    addi a0, a0, 12    # Skip the 12-byte PGM header by advancing the input pointer
    
loop_input:
    lb t1, 0(a0)    # Load 1 byte from input (pixel value)
    sw t1, 0(a1)    # Store the pixel as a 32-bit integer in the output buffer
    
    addi a0, a0, 1    # Move to the next byte in the input buffer
    addi t0, t0, 1
    addi a1, a1, 4    # Move to the next word (4 bytes) in the output buffer
    
    blt t0, a2, loop_input    # If there are more pixels to process, continue looping
    
    jr ra  
    
# =======================================================
# FUNCTION: Classify decimal digit from input image
#   d = classify(A, B, input)
#
# Arguments:
#   a0 (string*)  - pathname of file with the weight matrix m0
#   a1 (string*)  - pathname of file with the weight matrix m1
#   a2 (string*)  - pathname of file with the input image in Raw PGM format
#
# Returns:
#   a0 (int) - value of the classified decimal digit
#
# =======================================================

classify:
    # save registers
    addi sp, sp, -16
    sw ra, 0(sp)
    sw s0, 4(sp)     # save path m0
    sw s1, 8(sp)     # save path m1
    sw s2, 12(sp)    # save path input

    # save arguments
    mv s0, a0        
    mv s1, a1        
    mv s2, a2     

    # load matrix m0 from file (weights need correction)
    mv a0, s0     
    la a1, m0_total   
    la a2, 100352        # buffer destination      
    jal ra, read_file    
    
    la a0, m0_total
    la a1, m0
    li a2, 100352
    jal ra, converts

    # load matrix m1 from file (weights need correction)
    mv a0, s1  
    la a1, m1_total  
    la a2, 1280                 # buffer destination    
    jal ra, read_file
    
    la a0, m1_total
    la a1, m1                
    li a2, 1280            # buffer destination 
    jal ra, converts

    # load matrix input from file
    mv a0, s2                # path to input .bin file
    la a1, input_total
    la a2, 796             # destination buffer
    jal ra, read_file
    
    la a0, input_total
    la a1, input
    li a2, 784  
    jal ra, input_no_header

    # compute h = matmul(m0, input)
    # input is raw PGM pixels (784x1), starting after header
    
    la a0, m0        # pointer to m0
    la a1, input     # pointer to input
    lw a2, h_m0      # rows m0 (128)
    lw a3, w_m0      # cols m0 (784)
    lw a4, h_input   # rows input (784)
    lw a5, w_input   # cols input (1)
    la a6, h         # pointer to h (result)
    jal ra, matmul

    # apply Relu to h
    la a0, h         # pointer to h
    lw a1, h_h       # rows h (128)
    jal ra, relu

    # compute o = matmul(m1, h)
    # m1 is already corrected (10x128)
    # h is ReLU output (128x1)
    la a0, m1        # pointer to m1
    la a1, h         # pointer to h
    lw a2, h_m1      # rows m1 (10)
    lw a3, w_m1      # cols m1 (128)
    lw a4, h_h       # rows h (128)
    lw a5, w_h       # cols h (1)
    la a6, o         # pointer to o (result)
    jal ra, matmul

    # compute argmax(o) to get the classified digit
    la a0, o         # pointer to o
    lw a1, h_o       # rows o (10)
    jal ra, argmax
    
    # print the result (value in a0)
    li a7, 1         # syscall 1 = print integer
    ecall            # print the digit

    # restore registers
    lw ra, 0(sp)
    lw s0, 4(sp)
    lw s1, 8(sp)
    lw s2, 12(sp)
    addi sp, sp, 16

    jr ra            # Return to caller

# =======================================================
# Exit procedures
# =======================================================

# Exits the program (with code 0)
exit:
    li a7, 93     # Syscall exit
    li a7, 10     # Exit syscall code
    ecall         # Terminate the program

# Exits the program with an error 
# Arguments: 
# a0 (int) is the error code 
# You need to load a0 the error to a0 before to jump here

error_36:
    li a0, 36
    j exit_with_error         
    
error_37:
    li a0, 37                 
    j exit_with_error         
    
error_38:
    li a0, 38                    
    j exit_with_error         
    
error_39: 
    li a0, 39                  
    j exit_with_error           

error_40:
    li a0, 40
    j exit_with_error
    
error_41:
    li a0, 41                        # Error code for file operation failure
    j exit_with_error

error_42:
    li a0, 42                        # Error code for invalid length
    j exit_with_error
    
exit_with_error:
    li a7, 93                        # Exit system call
    ecall                            # Terminate program
