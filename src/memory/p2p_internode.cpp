#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <pthread.h>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include "p2p_internode.hpp"
namespace {

struct DevAgentInfo {
    int cudaDev;
    int64_t busId;
    hsa_agent_t hsaAgent;
};

static pthread_mutex_t topoLock = PTHREAD_MUTEX_INITIALIZER;
static bool topoInited = false;
static char topoNet[32 * 1024];

static hsa_status_t iterateAgentCallback(hsa_agent_t agent, void* data) {
    DevAgentInfo* agentInfo = static_cast<DevAgentInfo*>(data);
    hsa_status_t status;
    uint32_t hsaPciBdfId = 0;
    uint32_t hsaPciDomainId = 0;

    status = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &hsaPciBdfId);
    if (status != HSA_STATUS_SUCCESS) {
        return status;
    }

    status = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &hsaPciDomainId);
    if (status != HSA_STATUS_SUCCESS) {
        return status;
    }

    uint32_t hsaBus = (hsaPciBdfId >> 8) & 0xFF;
    uint32_t hsaDevice = (hsaPciBdfId >> 3) & 0x1F;
    uint32_t hsaFunction = hsaPciBdfId & 0x07;

    uint32_t devDomainId = agentInfo->busId >> 20;
    uint32_t devBus = (agentInfo->busId >> 12) & 0xFF;
    uint32_t devDevice = (agentInfo->busId >> 4) & 0x1F;
    uint32_t devFunction = agentInfo->busId & 0x07;

    if (hsaPciDomainId == devDomainId && hsaBus == devBus &&
        hsaDevice == devDevice && hsaFunction == devFunction) {
        agentInfo->hsaAgent = agent;
    }

    return HSA_STATUS_SUCCESS;
}

static bool busIdToInt64(const char* busId, int64_t* id) {
    char hexStr[17];
    int hexOffset = 0;
    for (int i = 0; hexOffset < sizeof(hexStr) - 1; i++) {
        char c = busId[i];
        if (c == '.' || c == ':') continue;
        if ((c >= '0' && c <= '9') ||
            (c >= 'A' && c <= 'F') ||
            (c >= 'a' && c <= 'f')) {
            hexStr[hexOffset++] = busId[i];
        } else break;
    }
    hexStr[hexOffset] = '\0';
    *id = strtol(hexStr, NULL, 16);
    return true;
}

static bool getBusId(int cudaDev, int64_t* busId) {
    char busIdStr[] = "00000000:00:00.0";
    if (hipDeviceGetPCIBusId(busIdStr, sizeof(busIdStr), cudaDev) != hipSuccess) {
        return false;
    }
    return busIdToInt64(busIdStr, busId);
}

static bool loadTopoFile() {
    if (__atomic_load_n(&topoInited, __ATOMIC_ACQUIRE)) {
        return true;
    }
    pthread_mutex_lock(&topoLock);
    if (!__atomic_load_n(&topoInited, __ATOMIC_ACQUIRE)) {
        memset(topoNet, 0, sizeof(topoNet));
        int fd = open("/sys/class/hsd/hsd/link_topo", O_RDONLY);
        if (fd >= 0) {
            int ofs = 0;
            int total = sizeof(topoNet) - 1;
            while (1) {
                int sz = read(fd, topoNet + ofs, total);
                if (sz == 0 || sz < 0) break;
                if (sz > 0) {
                    ofs += sz;
                    total -= sz;
                }
            }
            close(fd);
        }
        __atomic_store_n(&topoInited, true, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&topoLock);
    return true;
}

} // anonymous namespace

bool getDevAgent(int cudaDev, hsa_agent_t* pAgent) {
    DevAgentInfo agentInfo = {0};
    agentInfo.cudaDev = cudaDev;

    if (!getBusId(cudaDev, &agentInfo.busId)) {
        return false;
    }

    if (hsa_iterate_agents(iterateAgentCallback, &agentInfo) != HSA_STATUS_SUCCESS) {
        return false;
    }

    if (agentInfo.hsaAgent.handle == 0) {
        return false;
    }

    *pAgent = agentInfo.hsaAgent;
    return true;
}

bool getDevFabricUniqueID(int cudaDev, char uniqueID[], int size) {
    if (size < 32) {
        return false;
    }

    hipUUID uuid;
    if (hipDeviceGetUuid(&uuid, cudaDev) != hipSuccess) {
        return false;
    }
    memset(uniqueID, 0, 32);
    memcpy(uniqueID, uuid.bytes, 16);
    size = 32;
    return true;
}

bool fabricIdInTopo(char* ID, int size) {
    if (size < 32) {
        return false;
    }
    if (!loadTopoFile()) {
        return false;
    }

    if (strstr(topoNet, ID) != nullptr) {
        return true;
    }
    return false;
}

hipError_t p2pExportInterNodeBuffer(void* ptr, size_t size, hsa_ext_rpc_memory_t* rpcHandle) {
    hsa_status_t ret = hsa_ext_rpc_memory_create(ptr, size, rpcHandle);
    if (ret != HSA_STATUS_SUCCESS) {
        return  hipErrorUnknown;
    }
    return hipSuccess;
}

hipError_t p2pImportInterNodeBuffer(const hsa_ext_rpc_memory_t* rpcHandle, int curCudaDev, void** pMappedPtr) {
    hsa_agent_t agent{0};
    if (!getDevAgent(curCudaDev, &agent)) {
        return hipErrorUnknown;
    }

    hsa_status_t ret = hsa_ext_rpc_memory_attach(rpcHandle, 1, &agent, pMappedPtr);


    if (ret != HSA_STATUS_SUCCESS) {
        return hipErrorUnknown;
    }
    return hipSuccess;
}

hipError_t p2pFreeInterNodeBuffer(void* mappedPtr) {
    hsa_status_t ret = hsa_ext_rpc_memory_detach(mappedPtr);
    if (ret != HSA_STATUS_SUCCESS) {
        return hipErrorUnknown;
    }
    return hipSuccess;
}
