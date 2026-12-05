// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include <gtest/gtest.h>

#include <holoscan/authoring/registry.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/operators/inference/inference.hpp>
#include <holoscan/operators/inference/operator_catalog.hpp>

namespace holoscan::ops {
namespace {

// REQ: GRAPH-035
// REQ: GRAPH-016
TEST(InferenceOperatorIdentity, ProviderCatalogAndConsumerAgreeOnTheExactType) {
  ASSERT_TRUE(register_inference_operator_catalog());
  const auto row = authoring::authoring_registry().operator_type("holoscan.inference.InferenceOp");
  ASSERT_TRUE(row);
  auto graph = std::make_unique<Graph>("inference-exported-identity");
  const auto provider_created = row->get().add_to_graph(*graph, "provider", nullptr);
  auto recovered = graph->handle<InferenceOp>("provider");
  EXPECT_TRUE(provider_created.graph_valid());
  EXPECT_TRUE(recovered.graph_valid());
  EXPECT_EQ(recovered.name(), "provider");
  EXPECT_TRUE(recovered->params().model_path_map.empty());
  const auto consumer_erased = authoring::OpaqueOperatorRef::from_handle(recovered);
  EXPECT_TRUE(row->get().ports(consumer_erased).empty());

  auto lifecycle = graph->lifecycle();
  row->get().lifecycle_allow_self_restart(lifecycle, consumer_erased);
  lifecycle.allow_external_restart(recovered);
  const auto view = graph->view();
  ASSERT_EQ(view.vertices().size(), 1U);
  ASSERT_EQ(view.lifecycle_restart_permissions().size(), 2U);
  EXPECT_EQ(view.lifecycle_restart_permissions()[0].origin, LifecycleRestartOrigin::kSelf);
  EXPECT_EQ(view.lifecycle_restart_permissions()[1].origin, LifecycleRestartOrigin::kExternal);
  for (const auto& permission : view.lifecycle_restart_permissions()) {
    EXPECT_EQ(permission.target, view.vertices().front().id);
    EXPECT_FALSE(permission.requester.has_value());
  }
  EXPECT_THROW(row->get().lifecycle_allow_self_restart(lifecycle, consumer_erased), RuntimeError);
  EXPECT_EQ(graph->view().lifecycle_restart_permissions().size(), 2U);
  try {
    (void)graph->handle<Operator<InferenceOpParams>>("provider");
    FAIL() << "the parameterized base was accepted as the concrete InferenceOp";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(error.code(), ErrorCode::kIncompatible);
    EXPECT_EQ(make_error(error).message, "GRAPH_OPERATOR_TYPE_MISMATCH");
  }
  graph.reset();
  EXPECT_FALSE(provider_created.graph_valid());
  EXPECT_FALSE(recovered.graph_valid());
  EXPECT_FALSE(consumer_erased.graph_valid());
  EXPECT_THROW((void)recovered->params(), RuntimeError);
  EXPECT_THROW(row->get().lifecycle_allow_external_restart(lifecycle, consumer_erased),
               RuntimeError);
}

}  // namespace
}  // namespace holoscan::ops
