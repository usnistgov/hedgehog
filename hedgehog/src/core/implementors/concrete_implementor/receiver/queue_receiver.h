 //  NIST-developed software is provided by NIST as a public service. You may use, copy and distribute copies of the
//  software in any medium, provided that you keep intact this entire notice. You may improve, modify and create
//  derivative works of the software or any portion of the software, and you may copy and distribute such modifications
//  or works. Modified works should carry a notice stating that you changed the software and should note the date and
//  nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the
//  source of the software. NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND,
//  EXPRESS, IMPLIED, IN FACT OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF
//  MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR
//  WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE
//  CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS
//  THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE. You
//  are solely responsible for determining the appropriateness of using and distributing the software and you assume
//  all risks associated with its use, including but not limited to the risks and costs of program errors, compliance
//  with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of
//  operation. This software is not intended to be used in any situation where a failure could cause risk of injury or
//  damage to property. The software developed by NIST employees is not subject to copyright protection within the
//  United States.

#ifndef HEDGEHOG_QUEUE_RECEIVER_H
#define HEDGEHOG_QUEUE_RECEIVER_H

#include <iostream>
#include <cassert>
#include <queue>
#include <mutex>
#include <set>
#include <utility>

#include "../../../abstractions/base/input_output/receiver_abstraction.h"
#include "../../implementor/implementor_receiver.h"

/// @brief Hedgehog main namespace
namespace hh {

/// @brief Hedgehog core namespace
namespace core {

/// @brief Hedgehog implementor namespace
namespace implementor {

/// @brief Concrete implementation of the receiver core abstraction for a type using a std::queue
/// @tparam Input Input data type
template<class Input>
class QueueReceiver : public ImplementorReceiver<Input> {
 private:
  const behavior::CanReceive<Input> &canReceive_ = defaultCanReceive(); ///< User abstraction for filtering receiving data

  std::unique_ptr<std::queue<std::shared_ptr<Input>>> const queue_ = nullptr; ///< Queue storing to be processed data

  std::unique_ptr<std::set<abstraction::SenderAbstraction<Input> *>> const
      senders_ = nullptr; ///< List of senders attached to this receiver

  size_t maxSize_ = 0; ///< Maximum size attained by the queue

  std::mutex
    queueMutex_{}, ///< Mutex protecting the queue from multiple access
    sendersMutex_{}; ///< Mutex protecting the list of connecting senders

 public:
  /// @brief Default constructor
  explicit QueueReceiver(const behavior::CanReceive<Input> &canReceive = defaultCanReceive()):
    canReceive_(canReceive),
    queue_(std::make_unique<std::queue<std::shared_ptr<Input>>>()),
    senders_(std::make_unique<std::set<abstraction::SenderAbstraction<Input> *>>()) {
  }

  /// @brief Default destructor
  virtual ~QueueReceiver() = default;

  /// @brief Receive a data and store it in the queue
  /// @param data Data to store
  /// @return True
  bool receive(std::shared_ptr<Input> data) final {
    [[unlikely]] if(!canReceive_.canReceive(data)) return true;

    std::lock_guard<std::mutex> lck(queueMutex_);
    queue_->push(data);
    maxSize_ = std::max(queue_->size(), maxSize_);
    return true;
  }

  /// @brief Get a data from the queue
  /// @warning The queue should not be empty
  /// @param data Data to get from the queue
  /// @return The data in front of the queue
  [[nodiscard]] bool getInputData(std::shared_ptr<Input> &data) override {
    std::lock_guard<std::mutex> lck(queueMutex_);
    bool ret = false;
    if(!queue_->empty()){
      data = queue_->front();
      queue_->pop();
      ret = true;
    }
    return ret;
  }

  /// @brief Accessor to the current size of the queue
  /// @return Current size of the queue
  [[nodiscard]] size_t numberElementsReceived() override {
//    std::lock_guard<std::mutex> lck(sendersMutex_);
    return queue_->size();
  }

  /// @brief Accessor to the maximum queue size
  /// @return Maximum queue size
  [[nodiscard]] size_t maxNumberElementsReceived() const override { return maxSize_; }

  /// @brief Test if the queue is empty
  /// @return True if the queue is empty, else false
  [[nodiscard]] bool empty() override {
//    std::lock_guard<std::mutex> lck(sendersMutex_);
    return queue_->empty();
  }

  /// @brief Accessor to the set of connected senders
  /// @return Set of connected senders
  [[nodiscard]] std::set<abstraction::SenderAbstraction<Input> *> const &connectedSenders() const override {
    return *senders_;
  }

  /// @brief Add a sender to the set of connected senders
  /// @param sender Sender to add
  void addSender(abstraction::SenderAbstraction<Input> *const sender) override {
    std::lock_guard<std::mutex> lck(sendersMutex_);
    senders_->insert(sender);
  }

  /// @brief Remove a sender to the set of connected senders
  /// @param sender Sender to remove
  void removeSender(abstraction::SenderAbstraction<Input> *const sender) override {
    std::lock_guard<std::mutex> lck(sendersMutex_);
    senders_->erase(sender);
  }

private:
  static const behavior::CanReceive<Input>& defaultCanReceive() {
    static const behavior::CanReceive<Input> defaultCanReceive{};
    return defaultCanReceive;
  }
};

/// @brief Concrete implementation of the receiver core abstraction for multiple types using a std::queue
/// @tparam Inputs List of input types
template<class ...Inputs>
class MultiQueueReceivers : public QueueReceiver<Inputs> ... {
 public:
  /// @brief Constructor using an abstraction for callbacks
  explicit MultiQueueReceivers(): QueueReceiver<Inputs>()... {}

  /// Default destructor
  virtual ~MultiQueueReceivers() = default;
};

}
}
}

#endif //HEDGEHOG_QUEUE_RECEIVER_H
