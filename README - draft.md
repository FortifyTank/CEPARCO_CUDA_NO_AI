# CPU vs GPU: Terrain Generation Comparison (REBUILT)

Google Colab Link: https://colab.research.google.com/drive/1Q-NDsctdLlZCkghURZnLbDGAohOrTfih?authuser=1#scrollTo=3sKgihAVVLyy

## Abstract
This project is a rebuild of our group's first CEPARCO project because the original code was AI-generated so I decided to write every line of code myself since I knew the formula for the terrain and wanted to explore what CUDA is. The program will only be using Mountain specifications and uses a pseudo-random seed like minecraft. I will compare sequential C and CUDA, which assigns threads, so see if they would produce identical results or time. This version is less optimized since I used a lot of variables and arrays but I can assure that AI was not used in any code generation.

## Inputs
Seed = Used linear congruential generator to shuffle rather than our old generator which return a 64 bit integer. 
Map sizes = The width and the heigh of the columns, the sizes vary from weird to normal sizes that are divisible by 8
Terrain parameter for mountain:
Base = 100, Average Height
Amplitdue = 90, How far the heights can move from base
Starting frequency = 0.004, a noise cell occur every 250 columns
Octaves = 6, a layer of details, it increase freqeuncy by 2 and weight by 0.5

## Process
The seeds is first randomized using the linear congruential generator, seed = (seed * seed_randomizer_one + seed_randomizer_two); a simpler formula so a little bit of randomness
We already have an array with 512 but we will only be using a for loop to loop for 256, we will use the random number then modulo it with the current last array such as for example 256, then we swap the value in array 256 with that value for example 170, so slot 170 now contains 256 and slot 256 contain 170. then we decrement current array target. we keep doing this until 0 and for example if the target is 256, we also are target 512, so they get the same value, since values from 257 and above are copies of the 1st.

We then find posts and grid, for the mountain with has a frequency of 0.004, there is basically a 250x250 grid in the entire map, and with posts on each of the corners, we first find the bias or the direction that each corner wants to go then we find the vote of each corner, such as by comparing the corner direction bias and how the post goes to the target, which will give negative values if to lower or postiive values to go higher, we blend all of those results by using the improxised perlin noise formula of 6t⁵ − 15t⁴ + 10t³ so that closer columns on a post get more weight, like they get stronger voting power, we blend them then we get a noise. However, we have 6 octaves, so the we compute again from the randomizer but with a smaller frequncy so for example from 250x250 cell size into something like 125x125, we repeat this as octaves get smaller, also additional octaves/layers get lesser weight so when we have 2 octaves for example, octave 2 noise gets halved, then added to octave 1 noise then we divide it by 1/5 (total weight). then we do the formula B + A (noise) to get the column, B is the base, then A is multiplied by noise, negative noise gives lower columns while postive noise gives higher.


## Related works and how this project differs
- we used the simple sigmoid func 6t⁵ − 15t⁴ + 10t³ perlin noise formula to get a smooth curve so closer posts get better weight instead of being linear
- This project's code is fully hand-type and did not use any AI generatior

## AI usage
- AI usage was in a bareminimal and if was used, it was used for checking syntax errors (althought we mostly relied on the syntax warning when compiling), documentation grammar fixes, and asking for sources for syntax since the official site of nvidia did not prive code examples but only variables.

## What is parallelized
per-column
CPU: it uses two nested loops to compute for each column (left to right) then move on to the next row and repeats.

## How it was parralelized for the GPU,
Since the CPU, the shuffled randomizer table was made by the cpu with 512 array size, it willbe sent to the GPU using cudaMalloc (we assign enough storage for the 512 array size which is about 512 x 4(size of ints) inside the the gpu memory). After we allocated memory we use cudaMemcpy (Basically Copy into memory using the argument direction host to device (host is cpu and device is gpu)), Inside the cuda memcpy is the destination (the targer) and the source (where we got the table from) so we select the CPU table variable from the 3rd paraemeter.

After we got the table to the gpu, One thread is assigned to do the math of a column, we have 16x16 blocks so each block will compute for a square box grid in the map, we compute for the grid size by doing map size + 15 / 16 in each direction, so if we get a map size of 17 + 15 / 16 we get 2 since integers are rounded up so we get 2 grids for that direction. Each thread is given a column by first finding the column corrdinates, such as by when the block is 2,1 and thread is 3,4 we multiply 2 x 16 (size of block) so we know that the start of the block is around column 32, then we add the thread 3 so we get 35, that is the x axis of the target column, then we do the same for the z axis, then we get the target column for the kernel. 

We timed 3 things from the GPU, the copy in(the table), the kernel (actual computation of the column for each height) and the copy back (copy the heights table (like an array) back to the cpu). We used CudaCreateEvent so that we can basically create a clock for each each of the events (stop and start) time, imagine we are saving the time frame for that time, so if we use CudaRecordTime(start) we can record the time where the cuda event started and CudaRecordTime(stop) to record the time where the program has ended. Since the recorded time are just timestamps, we will use Cudaelasped time (storetime, start, stop) which is basically just stop minus start but is a special for cuda since it records timestands not seconds, so storetime gets the time value, we also use cudaEventSynchronize cause if we don't the CPU will not wait for the threads because sometimes the GPU is treated as something that can run not connected to CPU so we force the CPU to wait.

Additionally, I created another memory location space in the CPU for the GPU which is heights_GPU, so the Heights_from_gpu its values is send to heights_GPU so that we can compare the Heights (the cpu) to the heights_Gpu to check if their height values are the same. We used Fmad and without fmad then just used a simple mismatch using a for loop in the CPU. This was sent back using CudaMemcpy but uses device to host for direction arguement. 

CPU is timed using clock_T, this is different since imagine its like where the cpu records the clock timestamp then we do clockend minus clock start, multiplied by 1000 divided by Clocks per sec. We divide it by clocks per sec because different pc's have different clocks and 1000 so that the answer is in ms.

After we did all of these processes, se freed all memory or else the memory will be stuck their getting unused space and destroyed the events or else they are lingering for something to happen (a command).

## What is not parallelized
The randomizer table because we need it to be consistent so taht both the CPU and GPU have equal heights. CPU multicore performance (not sure if colab has this).Different types of memory such as prefetch, no prefetch, or shared memory/constant memory from original proposal

## Outputs
Our outputs are the heightmap which is the Y axis like in minecraft and the top view we have the x and z axis for the width and height. We will also output the timing per map size such as for the copy in, kernel, copy back, and average. The 1st run will be not included because it has startup time which can change the ooutput dramastically. We also have a mismatch counter to count how many difference were from CPu vs GPU terrain generation and the speedup multiplier on how much GPU beats CPU.

## Platform
Google Colab = NVIDIA-SMI 580.82.07, Driver Version: 580.82.07, CUDA Version: 13.0 V13.0.88, GPU = Tesla T4
CPU version = couldn't check I ran out of Colab usage

## Compile commands
!nvcc --fmad=false GPU.cu -o GPU
!./GPU
# weird maps sizes test, DO NOT RUN

!nvcc GPU.cu -o GPU
!./GPU
# weird sizes test WITHOUT FMAD FALSE DO NOT RUN

!nvcc --fmad=false GPU.cu -o GPU
!./GPU #with fmad false

!nvcc GPU.cu -o GPU
!./GPU
#no fmad false

fmad = fused multiply add, can change float.

## Tolerances in our project
The noise math will only use 32-bit float so both answers will not have that much rounding issues. Also for the height (y values) we are clamping it down (floor) so that we enocunter rounding issues less. We have limits as well for the mountain terrain, with a base of 100, it can go up or down by 90 (the amplitude), And we compare the values for a mismatch to check if the values are the same. for finding the grid, we also use floor, to find the minimum block required for a specific direction (x, y).

## Results
Average over 10 runs minus 1 (the startup run)
A single thread is GPU total is copy in + kernel + copy out
Speedup is CPU time divided by GPU

WEIRD SIZES WITH FMAD

map size 1 x 1
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.001000
average_gpu_time_total: 0.044963
average_gpu_time_copy_in: 0.023328
average_gpu_time_kernel: 0.010915
average_gpu_time_copy_back: 0.010720
speedup_time_total: 0.022240
speedup_time_kernel: 0.091615

map size 16 x 17
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.114900
average_gpu_time_total: 0.049146
average_gpu_time_copy_in: 0.023328
average_gpu_time_kernel: 0.011757
average_gpu_time_copy_back: 0.014061
speedup_time_total: 2.337951
speedup_time_kernel: 9.773067

map size 17 x 16
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.133800
average_gpu_time_total: 0.050022
average_gpu_time_copy_in: 0.023328
average_gpu_time_kernel: 0.013363
average_gpu_time_copy_back: 0.013331
speedup_time_total: 2.674801
speedup_time_kernel: 10.012571

map size 15 x 15
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.092300
average_gpu_time_total: 0.046701
average_gpu_time_copy_in: 0.023328
average_gpu_time_kernel: 0.011939
average_gpu_time_copy_back: 0.011434
speedup_time_total: 1.976411
speedup_time_kernel: 7.730837

map size 30 x 50
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.630600
average_gpu_time_total: 0.047981
average_gpu_time_copy_in: 0.023328
average_gpu_time_kernel: 0.011939
average_gpu_time_copy_back: 0.012714
speedup_time_total: 13.142757
speedup_time_kernel: 52.817616

map size 4096 x 17
mistmatch counter 0
runs recorded 10
average_cpu_time: 31.223902
average_gpu_time_total: 0.153587
average_gpu_time_copy_in: 0.023328
average_gpu_time_kernel: 0.034816
average_gpu_time_copy_back: 0.095443
speedup_time_total: 203.297562
speedup_time_kernel: 896.826233

map size 17 x 4096
mistmatch counter 0
runs recorded 10
average_cpu_time: 31.116598
average_gpu_time_total: 0.163536
average_gpu_time_copy_in: 0.023328
average_gpu_time_kernel: 0.042922
average_gpu_time_copy_back: 0.097286
speedup_time_total: 190.273712
speedup_time_kernel: 724.963562

map size 4095 x 4095
mistmatch counter 0
runs recorded 10
average_cpu_time: 8080.291504
average_gpu_time_total: 21.266514
average_gpu_time_copy_in: 0.023328
average_gpu_time_kernel: 6.782729
average_gpu_time_copy_back: 14.460451
speedup_time_total: 379.953735
speedup_time_kernel: 1191.303833















WEIRD SIZES WITHOUT FMAD
map size 16 x 16
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.163800
average_gpu_time_total: 0.052794
average_gpu_time_copy_in: 0.022272
average_gpu_time_kernel: 0.017021
average_gpu_time_copy_back: 0.013501
speedup_time_total: 3.102649
speedup_time_kernel: 9.623520

map size 32 x 32
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.652700
average_gpu_time_total: 0.054374
average_gpu_time_copy_in: 0.022272
average_gpu_time_kernel: 0.017245
average_gpu_time_copy_back: 0.014858
speedup_time_total: 12.003809
speedup_time_kernel: 37.849091

map size 48 x 48
mistmatch counter 0
runs recorded 10
average_cpu_time: 1.495000
average_gpu_time_total: 0.062253
average_gpu_time_copy_in: 0.022272
average_gpu_time_kernel: 0.021814
average_gpu_time_copy_back: 0.018166
speedup_time_total: 24.014982
speedup_time_kernel: 68.532707

map size 64 x 64
mistmatch counter 0
runs recorded 10
average_cpu_time: 2.700900
average_gpu_time_total: 0.066707
average_gpu_time_copy_in: 0.022272
average_gpu_time_kernel: 0.023526
average_gpu_time_copy_back: 0.020909
speedup_time_total: 40.488888
speedup_time_kernel: 114.802948

map size 256 x 256
mistmatch counter 1
runs recorded 10
average_cpu_time: 41.828705
average_gpu_time_total: 0.170080
average_gpu_time_copy_in: 0.022272
average_gpu_time_kernel: 0.043722
average_gpu_time_copy_back: 0.104086
speedup_time_total: 245.935455
speedup_time_kernel: 956.705750

map size 512 x 512
mistmatch counter 2
runs recorded 10
average_cpu_time: 143.686981
average_gpu_time_total: 0.518391
average_gpu_time_copy_in: 0.022272
average_gpu_time_kernel: 0.131123
average_gpu_time_copy_back: 0.364995
speedup_time_total: 277.179016
speedup_time_kernel: 1095.816650

map size 1024 x 1024
mistmatch counter 5
runs recorded 10
average_cpu_time: 467.326263
average_gpu_time_total: 1.508986
average_gpu_time_copy_in: 0.022272
average_gpu_time_kernel: 0.432019
average_gpu_time_copy_back: 1.054694
speedup_time_total: 309.695618
speedup_time_kernel: 1081.725708
a
map size 4096 x 4096
mistmatch counter 66
runs recorded 10
average_cpu_time: 8055.134277
average_gpu_time_total: 22.017044
average_gpu_time_copy_in: 0.022272
average_gpu_time_kernel: 6.410985
average_gpu_time_copy_back: 15.583786
speedup_time_total: 365.859039
speedup_time_kernel: 1256.458130
















Run WITH FMAD
map size 16 x 16
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.122400
average_gpu_time_total: 0.049616
average_gpu_time_copy_in: 0.019904
average_gpu_time_kernel: 0.014442
average_gpu_time_copy_back: 0.015270
speedup_time_total: 2.466946
speedup_time_kernel: 8.475515

map size 32 x 32
mistmatch counter 0
runs recorded 10
average_cpu_time: 0.440700
average_gpu_time_total: 0.045171
average_gpu_time_copy_in: 0.019904
average_gpu_time_kernel: 0.011958
average_gpu_time_copy_back: 0.013309
speedup_time_total: 9.756217
speedup_time_kernel: 36.852753

map size 48 x 48
mistmatch counter 0
runs recorded 10
average_cpu_time: 1.092300
average_gpu_time_total: 0.054605
average_gpu_time_copy_in: 0.019904
average_gpu_time_kernel: 0.016611
average_gpu_time_copy_back: 0.018090
speedup_time_total: 20.003738
speedup_time_kernel: 65.756836

map size 64 x 64
mistmatch counter 0
runs recorded 10
average_cpu_time: 1.856800
average_gpu_time_total: 0.058547
average_gpu_time_copy_in: 0.019904
average_gpu_time_kernel: 0.017354
average_gpu_time_copy_back: 0.021290
speedup_time_total: 31.714581
speedup_time_kernel: 106.997978

map size 256 x 256
mistmatch counter 0
runs recorded 10
average_cpu_time: 29.985498
average_gpu_time_total: 0.150339
average_gpu_time_copy_in: 0.019904
average_gpu_time_kernel: 0.033440
average_gpu_time_copy_back: 0.096995
speedup_time_total: 199.452271
speedup_time_kernel: 896.695496

map size 512 x 512
mistmatch counter 0
runs recorded 10
average_cpu_time: 120.078598
average_gpu_time_total: 0.448643
average_gpu_time_copy_in: 0.019904
average_gpu_time_kernel: 0.084659
average_gpu_time_copy_back: 0.344080
speedup_time_total: 267.648346
speedup_time_kernel: 1418.376221

map size 1024 x 1024
mistmatch counter 0
runs recorded 10
average_cpu_time: 472.260681
average_gpu_time_total: 1.543130
average_gpu_time_copy_in: 0.019904
average_gpu_time_kernel: 0.453981
average_gpu_time_copy_back: 1.069245
speedup_time_total: 306.040833
speedup_time_kernel: 1040.265625

map size 4096 x 4096
mistmatch counter 0
runs recorded 10
average_cpu_time: 8062.762695
average_gpu_time_total: 22.445120
average_gpu_time_copy_in: 0.019904
average_gpu_time_kernel: 6.782625
average_gpu_time_copy_back: 15.642595
speedup_time_total: 359.221191
speedup_time_kernel: 1188.737793



## Discussion and analysis
With fmad false every test had 0 matches for the standard and edge cases, we noticed that the larger the map, the higher the hances of getting errors, we believed this occurs because the table lookup can give more decimal answers which may repeat some values that cannot be rounder/clamped properly. This is something like its suppose to be a whole number but its very last digits are different which is why when clamped, it can give very different values(just speculation). However, we noticed that with FMA false, the kernel runs a bit faster. 22.445120ms for with FMAD and 22.017044 without fmad. so very small speed difference

The CPU is guaranteed to be fine sinceits logic is just a for loop so it knows the map size, but for GPU it splits into block grids, so it may capture some spots that are empty. These are handled because the GPU first checks if the column is within the map size, so if its not, no computation is done, and the thread returns with nothing to give. This is also why we use CudaEventSynchronize sot hat the heights_gpu gets properly full become being send back

At 1x1 the GPU is a lot slower as the CPU only took 0.001000 while the GPU total time is 0.044963. What I ntoiced is that in smaller maps, the copy in, kernel and copy back have fixed minimum times, for copy in its around 0.019904ms, for kernel its 0.011, for copy back its around 0.014ms. So their is a fixed time for the GPU, but the moment the map gets a little bigger like 16x16, the GPU wins entirely, so average CPU is 0.1, and average GPU time is 0.04. So we expect the higher end the GPU, compared to a higher end CPU, its compute time will also increase with a lrager budget. However we notice the copy back time is much larger that the kernel time such as 0.017354ms kernel time and 0.021290 for copy back. The copy back also increase more than the kernel as the map size larger. We believe this may be due to a data bus limits from GPU to CPU. If we only consider the GPU kernel, we notice that the GPU is also always faster than the CPU, this is due to that thread may work in unison at the same clock the CPU is forced to do it one by one, the transfer to a new column to solve is slowing down the CPU. For Total CPU vs TOTAL gpu time, its not as good as kernel only because of the copy back time taking a lrager portion of the GPU total time but its still as good because the total speedup time for total is 359x for the largest map but its 1188x for the kernel of biggest map.

The Table copy stays the same which is 512 arrays times 4 bytes (size of an int) which is why the size is around 4KB. Dont need to malloc the table for CPU becauses its already in CPU memory but we are using Malloc for CPU heights and CudaMalloc for GPU. Malloc for the  CPU heights, GPU heights to be transsfers, and CudaMalloc for the table, and GPU heights in GPU

We also noticed that the wide maps are faster than the tall maps, we believe this occured because we have warps which has 32 threads each, and they insert themselves into a block like in a CPU, straight up from left to right, top to bottom, 32 threads flushed in, so the columns which are beyond the limits don't get computed first and are thrown away.

The copy in value is the same because it was recorded before the run loop 

## Questions we got from presentation
1. Which Cuda Version did I use?
- Cuda 13 for Google Colab

2. How did I set up my CPU and GPU
For the CPU
int *memory_heights = (int*)malloc(map_size_x * map_size_z * sizeof(int));
// allocating memory for the heights for the CPU
int *heights_from_gpu = (int*)malloc(map_size_x * map_size_z * sizeof(int));
// allocating memory for the height from the GPU that will be transferred to the CPU
malloc = memory allocation, allocating memory in the CPU, we multiply it by 4 because each of our data from heights and data is 4 bytes (int)

int *heights_gpu; //pointer in our CPU but data is point to GPU mem
      cudaMalloc(&heights_gpu, (map_size_x * map_size_z) * sizeof(int)); //
// allocating memory in GPU for the heights

int *randomizer_table_gpu; //pointer in CPU but data is pointing to GPU memory (randomizer_table_gpu is in gpu mem)
    //where we allocated memory for table, since we have 512 table and each one is int, so we allocate 512 x 4 (size of int) memory INSIDEE the GPU
    cudaMalloc(&randomizer_table_gpu, 512 * sizeof(int)); //table address in gpu, so the gpu holds the table in iuts own memory
//allocating memory in gpu for the randomizer table
cudaMalloc = Malloc but in gpu

We use a pointer because if we don't then we are copying the table for every loop, which is for GPU we "point" to the address of where the memory well be and when we acutally use CudaMalloc we use & because we are saying that the memory will be stored at this address (the gpu)
the int* happens because apparently when we used .cu files in google colab, it compile error cause its seen as C++ and we will be void so we use int to force convert it into int.

3. What did FMAD do?
FMA = basically makes rounding much more earlier by using fused multiply add.

4. How did we do bound check?
Each of the threads have a check before computing if the target column is within the map range, if not, don't do any computations and ignore. If we don't then we can write values outside the range of our memory which could break something or give error.

5. Which GPU memory types did I use?
Only used global memory because that is the default with Cuda Mallow, I knew the logic behind shared and cosntant memory but did not know how to code it at the time. Also my Free T4 GPU usage ran out so I can't test anymore.

How the AI wased
It was used in fixing grammar mistakes in this documentation, it was also utilized for tracking some variable name mistakes (sometimes I forgot I named map_size_z into map_size_y, because GPU thread assignment uses x and y as base default assignement and can't use z unless its 3D. Other errors were fixed by compiling and tracking.)