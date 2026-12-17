#pragma once
#include <cstdint>
#include <stdexcept>

namespace citlali::pipeline {
// M0 uses the original inputs. A feedback pass always refers to the
// immediately preceding total map. A controller may stop early on scientific
// evidence, but can never ask for feedback after the terminal map.
class FruitPass {
    std::int64_t index_,last_;
    FruitPass(std::int64_t index,std::int64_t last):index_(index),last_(last) {
        if(index<0 || index>last)throw std::invalid_argument("FRUIT pass outside configured budget");
    }
public:
    static FruitPass from_feedback_count(std::int64_t index,std::int64_t count) {
        return FruitPass(index,count);
    }
    static FruitPass from_map_count(std::int64_t index,std::int64_t count) {
        if(count<1)throw std::invalid_argument("FRUIT requires an initial map");
        return FruitPass(index,count-1);
    }
    bool uses_previous() const { return index_>0; }
    bool terminal() const { return index_==last_; }
    std::int64_t index() const { return index_; }
    FruitPass next() const {
        if(terminal())throw std::logic_error("FRUIT requested after terminal map");
        return FruitPass(index_+1,last_);
    }
};
} // namespace citlali::pipeline
