
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <ctime>
#include <vector>



#define BLOCK_SIZE_CONV 16
#define BLOCK_SIZE 8
#define MAX_THREADS 1024
#define MAX_BLOCKS 65535

#define CEIL_DIV(m,n) ( (m) + (n) - 1 ) / (n)
#define HARDTANH(x) ((x) < (-1.0)) ? (-1.0) : (((x) <= (1.0)) ? (x) : (1.0))

#define ABS(x) (((x) < (0)) ? (-x) : (x))
#define SIGN(x) (((x) < (0)) ? (-1) : (1))


typedef float (*Operation)(float, float);


__device__ float op1(float a, float b) { return a + b; }
__device__ float op2(float a, float b) { return a - b; }
__device__ float op3(float a, float b) { return (a >= 0) ? b : -b; }
__device__ float op4(float a, float b) { return (a < b) ? a : b; }
__device__ float op5(float a, float b) { return (a > b) ? a : b; }
__device__ float op6(float a, float b) { return (a > 0) ? 1 : ((a < 0) ? -1 : 0); }
__device__ float op7(float a, float b) { return (a < 0) ? -a : a; }
__device__ float op8(float a, float b) { return a; } 
__device__ float op9(float a, float b) { return -a;}
__device__ float op10(float a, float b) { return (a >= 0) ? a : 0;}
__device__ float op11(float a, float b) { return (a <= 0) ? a : 0;}

__device__ Operation opTable[] = {
    nullptr, 
    op1,     
    op2,    
    op3, 
    op4, 
    op5, 
    op6, 
    op7,      
    op8,
    op9,
    op10,
    op11
};


__device__ void executeGraph(const int* operations, float* values, int numOps) {
    // int opIdx = threadIdx.x + blockIdx.x * blockDim.x;
    // printf("%d,%d,%d,%d\n",numOps);
    for (int opIdx=0; opIdx<numOps; opIdx++) {

        
        int v_id = operations[opIdx * 4];
        int op_id = operations[opIdx * 4 + 1];
        int arg1_id = operations[opIdx * 4 + 2];
        int arg2_id = operations[opIdx * 4 + 3];
        // printf("%d,%d,%d,%d,%d\n",v_id,op_id,arg1_id,arg2_id,numOps);

        Operation op = opTable[op_id];
        

        float arg1 = (arg1_id >= 0) ? values[arg1_id] : 0.0f;
        float arg2 = (arg2_id >= 0) ? values[arg2_id] : 0.0f;
        

        if (op != nullptr) {
            float result = op(arg1, arg2);
            values[v_id] = result;
        }
    }
    // printf("%f,%f,%f,%f,%f,%f,%f,%f\n",values[0],values[1],values[2],values[3],values[4],values[5],values[6],values[7]);
    // printf("%d\n",operations[0]);
}


__global__ void CONV(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ output,
    const int CiKhKw,
    const int NHoWo,
    const int Co,
    const int* __restrict__ type,
    const int numOps)
{

    int ww = CiKhKw;
    int wx = NHoWo;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bmy = blockDim.y;
    int bmx = blockDim.x;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int x_idx = threadIdx.x + blockIdx.x * blockDim.x;
    int y_idx = threadIdx.y + blockIdx.y * blockDim.y;

    // int numOps = sizeof(type) / (4 * sizeof(int));
    // printf("%d,%d,%d,%d,%d\n",numOps,sizeof(type),sizeof(int),sizeof(type[0]),type[3]);
    // printf("%d,%d,%d,%d,%d\n",type[0],type[1],type[2],type[3],type[4]);
    for(int wstep=0; wstep<Co; wstep+=gridDim.x*blockDim.x)
    {
        for(int xstep=0; xstep<NHoWo; xstep+=gridDim.y*blockDim.y)
        {
            __shared__ float SW[BLOCK_SIZE_CONV][BLOCK_SIZE_CONV];
            __shared__ float SX[BLOCK_SIZE_CONV][BLOCK_SIZE_CONV];

            __shared__ float SW2[BLOCK_SIZE_CONV][BLOCK_SIZE_CONV];
            __shared__ float SX2[BLOCK_SIZE_CONV][BLOCK_SIZE_CONV];
            float* Cfinal;

            float Csub = 0.0;
            float Csub1 = 0.0;
            float Csub2 = 0.0;

            for(int step=0; step<CiKhKw; step+=blockDim.x)
            {
                if((step+ty)<ww && (tx+bx*bmx+wstep)<Co)
                {
                    SW[threadIdx.y][threadIdx.x] = W[step+ty+tx*ww+(bx*bmx+wstep)*ww];
                }
                else
                {
                    SW[threadIdx.y][threadIdx.x] = 0.0;
                }
                if((xstep+y_idx)<wx && (tx+step)<CiKhKw)
                {
                    SX[threadIdx.y][threadIdx.x] = X[xstep+y_idx+tx*wx+(step)*wx];
                }
                else
                {
                    SX[threadIdx.y][threadIdx.x] = 0.0;
                }
                __syncthreads();

                    for (int k = 0; k < BLOCK_SIZE_CONV; k++)
                    {
                        float w_x;
                        float w_x1;
                        float w_x2;
                        

                        float h_values[] = {0, 0, 0, 0, 0, 0, SX[threadIdx.y][k], SW[k][threadIdx.x]};
                        executeGraph(type, h_values, numOps);
                        // w_x1 = SW[k][threadIdx.x] + SX[threadIdx.y][k];
                        // w_x1 = ABS(w_x1);
                        // // Csub1 += w_x1;
                        
                        // w_x2 = SW[k][threadIdx.x] - SX[threadIdx.y][k];
                        // w_x2 = ABS(w_x2);
                        // // Csub2 += w_x2;
                        // Csub1 += (w_x1 - w_x2);
                        Csub1 += h_values[0];
                        
                    }
                    __syncthreads();
            }


            // Csub = Csub1 - Csub2;
            Csub = Csub1;
            if((wstep+x_idx)<Co && (y_idx+xstep)<NHoWo)
            {
                //printf("%d\n",y_idx);
                output[(wstep+x_idx)*wx+(y_idx+xstep)] = Csub;
            }

        }
    }

}


__global__ void CONV_BACKWARD(
    const float* __restrict__ grad_y,
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ grad_w,
    float* __restrict__ grad_i,
    const int CiKhKw,
    const int NHoWo,
    const int Co,
    const int* __restrict__ type)
{

    int thread_y = blockIdx.y * blockDim.y + threadIdx.y;
    int thread_x = blockIdx.x * blockDim.x + threadIdx.x;
    int thread_num_y = gridDim.y * blockDim.y;
    int thread_num_x = gridDim.x * blockDim.x;
    int stride = blockDim.x;

    int ww = CiKhKw;
    int wx = NHoWo;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bmy = blockDim.y;
    int bmx = blockDim.x;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int x_idx = threadIdx.x + blockIdx.x * blockDim.x;
    int y_idx = threadIdx.y + blockIdx.y * blockDim.y;

    for(int wstep=0; wstep<Co; wstep+=gridDim.x*blockDim.x)
    {
        for(int xstep=0; xstep<NHoWo; xstep+=gridDim.y*blockDim.y)
        {
            __shared__ float SW[BLOCK_SIZE][BLOCK_SIZE]; //shared weight
            __shared__ float SX[BLOCK_SIZE][BLOCK_SIZE]; //shared input
            __shared__ float SG[BLOCK_SIZE][BLOCK_SIZE]; //shared grad_y
            __shared__ float SP_I[BLOCK_SIZE][BLOCK_SIZE][BLOCK_SIZE]; //shared psum for grad_i
            __shared__ float SP_W[BLOCK_SIZE][BLOCK_SIZE][BLOCK_SIZE]; //shared psum for grad_w
            //if((wstep+x_idx)<Co && (y_idx+xstep)<NHoWo)
            SG[threadIdx.y][threadIdx.x] = grad_y[(wstep+x_idx)*wx+(y_idx+xstep)];
            //printf("SG:%d,%d,%d,%d,%f\n",blockIdx.y,blockIdx.x,threadIdx.y,threadIdx.x,SG[threadIdx.y][threadIdx.x]);
            for(int step=0; step<CiKhKw; step+=stride)
            {
                if((step+ty)<ww && (tx+bx*bmx+wstep)<Co)
                    SW[threadIdx.y][threadIdx.x] = W[step+ty+tx*ww+(bx*bmx+wstep)*ww];
                else
                    SW[threadIdx.y][threadIdx.x] = 0.0;
                if((xstep+y_idx)<wx && (tx+step)<CiKhKw)
                    SX[threadIdx.y][threadIdx.x] = X[xstep+y_idx+tx*wx+(step)*wx];
                else
                    SX[threadIdx.y][threadIdx.x] = 0.0;

                __syncthreads();
                #pragma unroll
                for (int k = 0; k < stride; k++)
                {
                    float w_x1 = type[0] * SW[k][threadIdx.x] + type[1] * SX[threadIdx.y][k];
                    float w_x2 = type[2] * SW[k][threadIdx.x] + type[3] * SX[threadIdx.y][k];

                    //addernet 1 -1 -1 1
                    //cadder   1  0  0 1
                    SP_I[threadIdx.y][threadIdx.x][k] = (HARDTANH(w_x1)) * SG[threadIdx.y][threadIdx.x];
                    SP_W[threadIdx.y][threadIdx.x][k] = w_x2 * SG[threadIdx.y][threadIdx.x];

                }
                __syncthreads();

                float sum_i = 0.0;
                float sum_w = 0.0;
                // float c = 0.0;
                #pragma unroll
                for (int inner_counter = 0; inner_counter < stride; inner_counter++){
                    sum_i += SP_I[threadIdx.y][inner_counter][threadIdx.x];
                    sum_w += SP_W[inner_counter][threadIdx.x][threadIdx.y];;
                    // float sp = SP[inner_nhowo][threadIdx.x][threadIdx.y];
                    // float y = sp - c;
                    // float t = sum + y;
                    // c = t - sum - y;
                    // sum = t;
                }

                atomicAdd(&grad_i[(step + threadIdx.x) * NHoWo + (xstep+y_idx)], sum_i);
                atomicAdd(&grad_w[(wstep+x_idx) * CiKhKw + step + threadIdx.y], sum_w);
            }

        }
    }
}

void ADDER_CONV_GPU(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor y,
    torch::Tensor type,
    int numOps)
{
    int Co = w.size(0);
    int NHoWo = x.size(1);
    int CiKhKw = w.size(1);

    int thread_num_x;
    int thread_num_y;

    // printf("Co=%d, NHoWo=%d, CiKhKw=%d\n", Co, NHoWo, CiKhKw);
    // printf("xsize0=%d, xsize1=%d, wsize0=%d, wsize1=%d\n", x.size(0), x.size(1), w.size(0), w.size(1));

    thread_num_x = BLOCK_SIZE_CONV;
    thread_num_y = BLOCK_SIZE_CONV;

    
    dim3 blockDim(thread_num_x, thread_num_y);
    int a1 = CEIL_DIV(Co,thread_num_x);
    if (a1 > MAX_BLOCKS) {
        a1 = MAX_BLOCKS;   
    }
    int a2 = CEIL_DIV(NHoWo,thread_num_y);
    if (a2 > MAX_BLOCKS) {
        a2 = MAX_BLOCKS;
    }
    dim3 gridDim(a1, a2);

    AT_DISPATCH_ALL_TYPES(x.type(), "adder CONV kernel", ([&] {  
        CONV<<<gridDim, blockDim>>>(
        x.data<float>(),
        w.data<float>(),
        y.data<float>(),
        CiKhKw,
        NHoWo,
        Co,
        type.data<int>(),
        numOps);
    }));

}


void ADDER_BACKWARD_GPU(
    torch::Tensor grad_y,
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor grad_w,
    torch::Tensor grad_i,
    torch::Tensor type)
{
    /*
    *   input:  W: Co, CiKhKw
                X: CiKhKw, HoWoN
                grad_y: Co, HoWoN
    *   output: grad_i: CiKhKw, HoWoN
    *           grad_w: Co, CiKhKw
    *   grid/block/thread: 1/(Co/BLOCK_SIZE, NHoWo/BLOCK_SIZE)/(BLOCK_SIZE, BLOCK_SIZE)
    *   
    */
    int Co = w.size(0);
    int CiKhKw = w.size(1);
    int NHoWo = x.size(1);

    int thread_num_x;
    int thread_num_y;

            thread_num_x = BLOCK_SIZE;
        thread_num_y = BLOCK_SIZE;
        /*
    if ((Co % 8 == 0) && (NHoWo % 8 == 0)){
        thread_num_x = 8;
        thread_num_y = 8;
    }
    else if ((Co % 12 == 0) && (NHoWo % 12 == 0)){
        thread_num_x = 12;
        thread_num_y = 12;
    }
    else {
        printf("NHoWo and Co should be the multiple of 8 or 12 at the same time.\n");
        abort();
    }
*/
    dim3 blockDim(thread_num_x, thread_num_y);

    int a1 = CEIL_DIV(Co,thread_num_x);
    if (a1 > MAX_BLOCKS) {
        a1 = MAX_BLOCKS;   
    }
    int a2 = CEIL_DIV(NHoWo,thread_num_y);
    if (a2 > MAX_BLOCKS) {
        a2 = MAX_BLOCKS;
    }
    dim3 gridDim(a1, a2);
    
    AT_DISPATCH_ALL_TYPES(x.type(), "backward kernel", ([&] {
        CONV_BACKWARD<<<gridDim, blockDim>>>(
            grad_y.data<float>(),
            x.data<float>(),
            w.data<float>(),
            grad_w.data<float>(),
            grad_i.data<float>(),
            CiKhKw,
            NHoWo,
            Co,
            type.data<int>()
        );
      }));
}


