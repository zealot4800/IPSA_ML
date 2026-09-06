//
// Created by xilinx_0 on 1/26/22.
//

#include "ctrl_init_dataplane.h"

#include <sstream>

#define MAIN

int main (int argc, char * argv[]) {

#ifndef NO_CFG
    api::CfgClient cfg(grpc::CreateChannel("localhost:50051",
                                           grpc::InsecureChannelCredentials()));
    #ifdef MAIN
        if (argc < 2 || argc > 3) {
            std::cerr << "Usage: " << argv[0] << " <json_file> [quantized_vectors.txt]" << std::endl;
            return 1;
        }
        extract(argv[1], cfg);
        if (argc == 3) {
            std::ifstream vectors(argv[2]);
            if (!vectors) {
                std::cerr << "unable to open quantized vector file: " << argv[2] << std::endl;
                return 1;
            }
            std::string line;
            size_t row = 0;
            while (std::getline(vectors, line)) {
                ++row;
                std::replace(line.begin(), line.end(), ',', ' ');
                std::istringstream values(line);
                std::vector<int32_t> features;
                int64_t value = 0;
                while (values >> value) {
                    if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()) {
                        std::cerr << "quantized vector row " << row << " contains an out-of-range integer" << std::endl;
                        return 1;
                    }
                    features.push_back(static_cast<int32_t>(value));
                }
                if (features.empty()) continue;
                uint32_t prediction = 0;
                std::string error;
                if (!cfg.run_quantized_model(features, prediction, error)) {
                    std::cerr << "quantized vector row " << row << ": " << error << std::endl;
                    return 1;
                }
                std::cout << prediction << std::endl;
            }
        }
    #else
        extract("../../sw-src/controller/basic.json", cfg);
    #endif
#else
    extract("../../sw-src/controller/basic.json");
#endif

    return 0;
}
