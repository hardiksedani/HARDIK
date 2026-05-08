# Operating System Practical – Complete Codes and Theory

---

# 1. Shell Types and Default Shell

```sh
# Types of Shell
# 1. Bourne Shell (sh)
# 2. Bourne Again Shell (bash)
# 3. C Shell (csh)
# 4. Korn Shell (ksh)
# 5. Z Shell (zsh)

# Default shell in Linux is Bash Shell
```

---

# 2. Shell Script to Display Name, Directory, Shell, Calendar and Date

```sh
# Aim:
# To display name, current working directory,
# current shell, calendar and today's date

echo "Your Name : Hardik Sedani"

echo "Current Working Directory :"
pwd

echo "Current Shell :"
echo $SHELL

echo "Last 3 Months Calendar :"
ncal -B 3

echo "Next 3 Months Calendar :"
ncal -A 3

echo "Today's Date :"
date
```

---

# 3. Shell Script to Display Even Numbers

```sh
# Aim:
# To print even numbers between 1 to 100

for number in {1..100}
do
if [ $((number%2)) -eq 0 ]
then
echo $number
fi
done
```

---

# 4. Shell Script to Display Odd Numbers

```sh
# Aim:
# To print odd numbers between 1 to 100

for number in {1..100}
do
if [ $((number%2)) -ne 0 ]
then
echo $number
fi
done
```

---

# 5. System Calls

```c
/*
System Call:
A system call is an interface between
user program and operating system.

Types of System Calls:
1. Process Control
2. File Management
3. Device Management
4. Information Maintenance
5. Communication
6. Protection
*/
```

---

# 6. fork() System Call Program

```c
/*
Aim:
To demonstrate fork() system call

fork() creates child process
*/

#include<stdio.h>
#include<unistd.h>

int main()
{
    fork();

    printf("Process Created\n");

    return 0;
}
```

---

# 7. Program to Display Parent and Child Process ID

```c
/*
Aim:
To create parent and child process
and display process IDs
*/

#include<stdio.h>
#include<unistd.h>

int main()
{
    int process_id;

    process_id = fork();

    if(process_id == 0)
    {
        printf("Child Process ID = %d\n", getpid());
        printf("Parent Process ID = %d\n", getppid());
    }
    else
    {
        printf("Parent Process ID = %d\n", getpid());
    }

    return 0;
}
```

---

# 8. Program to Display WELCOME 8 Times

```c
/*
Aim:
To display WELCOME 8 times

3 fork() calls create 8 processes
Formula = 2^n
2^3 = 8
*/

#include<stdio.h>
#include<unistd.h>

int main()
{
    fork();
    fork();
    fork();

    printf("WELCOME\n");

    return 0;
}
```

---

# 9. Program to Display WELCOME 16 Times

```c
/*
Aim:
To display WELCOME 16 times

4 fork() calls create 16 processes
Formula = 2^n
2^4 = 16
*/

#include<stdio.h>
#include<unistd.h>

int main()
{
    fork();
    fork();
    fork();
    fork();

    printf("WELCOME\n");

    return 0;
}
```

---

# 10. wait() and exit() System Call Program

```c
/*
Aim:
To demonstrate wait() and exit()
system calls
*/

#include<stdio.h>
#include<unistd.h>
#include<stdlib.h>
#include<sys/wait.h>

int main()
{
    int process_id;

    process_id = fork();

    if(process_id == 0)
    {
        printf("Child Process Executing\n");

        exit(0);
    }
    else
    {
        wait(NULL);

        printf("Parent Process Executing\n");
    }

    return 0;
}
```

---

# 11. Semaphore Theory

```c
/*
Semaphore:
Semaphore is synchronization tool
used to avoid race condition.

Types of Semaphore:
1. Binary Semaphore
2. Counting Semaphore

Race Condition:
When multiple processes access
same resource simultaneously.
*/
```

---

# 12. Producer Consumer Program Using Semaphore

```c
/*
Aim:
To simulate Producer Consumer Problem
using semaphore
*/

#include<stdio.h>
#include<pthread.h>
#include<semaphore.h>

sem_t semaphore_variable;

void *producer_function()
{
    sem_wait(&semaphore_variable);

    printf("Producer Produces Item\n");

    sem_post(&semaphore_variable);
}

void *consumer_function()
{
    sem_wait(&semaphore_variable);

    printf("Consumer Consumes Item\n");

    sem_post(&semaphore_variable);
}

int main()
{
    pthread_t producer_thread;
    pthread_t consumer_thread;

    sem_init(&semaphore_variable,0,1);

    pthread_create(&producer_thread,NULL,producer_function,NULL);

    pthread_create(&consumer_thread,NULL,consumer_function,NULL);

    pthread_join(producer_thread,NULL);

    pthread_join(consumer_thread,NULL);

    return 0;
}
```

---

# 13. Scheduling Algorithms Theory

```c
/*
Types of CPU Scheduling Algorithms:
1. FCFS
2. SJF
3. Round Robin
4. Priority Scheduling

Preemptive Scheduling:
CPU can be taken before completion.
Example: Round Robin

Non-Preemptive Scheduling:
CPU remains with process till completion.
Example: FCFS
*/
```

---

# 14. FCFS Scheduling Program

```c
/*
Aim:
To implement FCFS CPU Scheduling
Algorithm
*/

#include<stdio.h>

int main()
{
    int burst_time[10];
    int waiting_time[10];
    int turnaround_time[10];
    int total_process;
    int i;

    printf("Enter Number of Processes : ");
    scanf("%d",&total_process);

    for(i=0;i<total_process;i++)
    {
        printf("Enter Burst Time of Process %d : ",i+1);
        scanf("%d",&burst_time[i]);
    }

    waiting_time[0] = 0;

    for(i=1;i<total_process;i++)
    {
        waiting_time[i] = waiting_time[i-1] + burst_time[i-1];
    }

    for(i=0;i<total_process;i++)
    {
        turnaround_time[i] = waiting_time[i] + burst_time[i];
    }

    printf("\nProcess\tBurst Time\tWaiting Time\tTurnaround Time\n");

    for(i=0;i<total_process;i++)
    {
        printf("P%d\t%d\t\t%d\t\t%d\n",
        i+1,
        burst_time[i],
        waiting_time[i],
        turnaround_time[i]);
    }

    return 0;
}
```

---

# 15. Memory Management Theory

```c
/*
Memory Management:
Technique to manage primary memory.

Memory Management Techniques:
1. MFT
2. MVT
3. Paging
4. Segmentation
5. Virtual Memory

Fragmentation Types:
1. Internal Fragmentation
2. External Fragmentation
*/
```

---

# 16. MFT Program

```c
/*
Aim:
To implement MFT and calculate
Internal Fragmentation

Formula:
Internal Fragmentation =
Partition Size - Process Size
*/

#include<stdio.h>

int main()
{
    int partition_size;
    int total_process;
    int process_size[10];
    int internal_fragmentation;
    int i;

    printf("Enter Partition Size : ");
    scanf("%d",&partition_size);

    printf("Enter Number of Processes : ");
    scanf("%d",&total_process);

    for(i=0;i<total_process;i++)
    {
        printf("Enter Size of Process %d : ",i+1);
        scanf("%d",&process_size[i]);
    }

    printf("\nProcess\tProcess Size\tInternal Fragmentation\n");

    for(i=0;i<total_process;i++)
    {
        internal_fragmentation = partition_size - process_size[i];

        printf("P%d\t%d\t\t%d\n",
        i+1,
        process_size[i],
        internal_fragmentation);
    }

    return 0;
}
```

---

# 17. Paging Theory

```c
/*
Paging:
Memory management technique in which
memory divided into pages and frames.

Page Fault:
Occurs when required page is not
present in main memory.

Page Replacement Algorithms:
1. FIFO
2. LRU
3. Optimal
*/
```

---

# 18. FIFO Page Replacement Program

```c
/*
Aim:
To implement FIFO Page Replacement
Algorithm
*/

#include<stdio.h>

int main()
{
    int page_reference_string[20];
    int memory_frames[3];
    int total_pages;
    int i,j;
    int page_fault = 0;
    int frame_position = 0;
    int found;

    printf("Enter Number of Pages : ");
    scanf("%d",&total_pages);

    printf("Enter Page Reference String : ");

    for(i=0;i<total_pages;i++)
    {
        scanf("%d",&page_reference_string[i]);
    }

    for(i=0;i<3;i++)
    {
        memory_frames[i] = -1;
    }

    for(i=0;i<total_pages;i++)
    {
        found = 0;

        for(j=0;j<3;j++)
        {
            if(memory_frames[j] == page_reference_string[i])
            {
                found = 1;
                break;
            }
        }

        if(found == 0)
        {
            memory_frames[frame_position] =
            page_reference_string[i];

            frame_position = (frame_position + 1) % 3;

            page_fault++;
        }
    }

    printf("Total Page Faults = %d",page_fault);

    return 0;
}
```

---

# 19. Deadlock Theory

```c
/*
Deadlock:
Situation where processes wait forever
for resources.

Deadlock Avoidance Algorithms:
1. Banker's Algorithm
2. Resource Allocation Graph
*/
```

---

# 20. Banker's Algorithm Program

```c
/*
Aim:
To implement Banker's Algorithm
*/

#include<stdio.h>

int main()
{
    int allocation[10][10];
    int maximum[10][10];
    int need[10][10];
    int total_process;
    int total_resources;
    int i,j;

    printf("Enter Number of Processes : ");
    scanf("%d",&total_process);

    printf("Enter Number of Resources : ");
    scanf("%d",&total_resources);

    printf("Enter Allocation Matrix :\n");

    for(i=0;i<total_process;i++)
    {
        for(j=0;j<total_resources;j++)
        {
            scanf("%d",&allocation[i][j]);
        }
    }

    printf("Enter Maximum Matrix :\n");

    for(i=0;i<total_process;i++)
    {
        for(j=0;j<total_resources;j++)
        {
            scanf("%d",&maximum[i][j]);
        }
    }

    printf("Need Matrix :\n");

    for(i=0;i<total_process;i++)
    {
        for(j=0;j<total_resources;j++)
        {
            need[i][j] = maximum[i][j] - allocation[i][j];

            printf("%d ",need[i][j]);
        }

        printf("\n");
    }

    return 0;
}
```

---

# Important Compilation Commands

```bash
# Compile C Program

gcc filename.c

# Run Program

./a.out

# Compile Semaphore Program

gcc semaphore.c -lpthread
```

---

# Important Viva Questions

```text
1. Which system call creates process?
Answer: fork()

2. Which system call terminates process?
Answer: exit()

3. Which system call waits for child process?
Answer: wait()

4. What is semaphore?
Synchronization tool.

5. What is race condition?
Simultaneous access causing incorrect output.

6. What is paging?
Memory divided into pages and frames.

7. What is page fault?
Required page not found in memory.

8. What is fragmentation?
Wastage of memory.

9. Types of fragmentation?
Internal and External.

10. FCFS is preemptive or non-preemptive?
Non-preemptive.
```
