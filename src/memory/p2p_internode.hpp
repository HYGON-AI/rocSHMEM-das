#ifndef P2P_INTERNODE_HPP
#define P2P_INTERNODE_HPP

#include <hsa/hsa_ext_gpu.h>
#include <stdint.h>
#include <stdbool.h>
#include <hip/hip_runtime.h>
bool getDevAgent(int cudaDev, hsa_agent_t* pAgent);

bool getDevFabricUniqueID(int cudaDev, char uniqueID[], int size);

bool fabricIdInTopo(char* ID, int size);
//hsa_ext_rpc_memory_t
hipError_t p2pExportInterNodeBuffer(void* ptr, size_t size, hsa_ext_rpc_memory_t* rpcHandle);

hipError_t p2pImportInterNodeBuffer(const hsa_ext_rpc_memory_t* rpcHandle, int curCudaDev, void** pMappedPtr);

hipError_t p2pFreeInterNodeBuffer(void* mappedPtr);


union MemHandleInner {
    hipIpcMemHandle_t hip_ipc_mem_handle;
    hsa_ext_rpc_memory_t hsa_mem_fabric_handle;
};

struct MemHandle {
    MemHandleInner inner;
    size_t size;
};

constexpr size_t HANDLE_SIZE = sizeof(MemHandle);
#endif
