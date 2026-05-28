from transformers import RobertaModel, RobertaForMaskedLM
from torch import nn
import torch
from transformers.models.roberta.modeling_roberta import MaskedLMOutput
from transformers.modeling_outputs import BaseModelOutputWithPooling


class RobertaModelWithGraph(RobertaModel):
    def __init__(self, config):
        super().__init__(config)
        self.graph_type_id = 0  

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        graph_embeds=None,         # new
        graph_attention_mask=None, # new
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        if (input_ids is None) and (inputs_embeds is None):
            raise ValueError("input_ids or inputs_embeds are required")
        if graph_embeds is None:
            raise ValueError("graph_embeds are required")

        text_embeds = self.embeddings.word_embeddings(input_ids) if input_ids is not None else inputs_embeds
        text_length = text_embeds.size(1)

        graph_length = graph_embeds.size(1)
        if graph_embeds.size(-1) != self.config.hidden_size:
            raise ValueError("graph embedding dimension must be the same as bert hidden size")

        inputs_embeds = torch.cat([text_embeds, graph_embeds], dim=1)
        batch_size, total_length = inputs_embeds.shape[:2]

        if token_type_ids is None:
            text_type = torch.zeros(batch_size, text_length, dtype=torch.long, device=inputs_embeds.device)
            graph_type = torch.full((batch_size, graph_length), self.graph_type_id, dtype=torch.long, device=inputs_embeds.device)
            token_type_ids = torch.cat([text_type, graph_type], dim=1)

        if position_ids is None:
            position_ids = torch.arange(text_length, dtype=torch.long, device=inputs_embeds.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
            graph_positions = torch.zeros(batch_size, graph_length, dtype=torch.long, device=inputs_embeds.device)
            position_ids = torch.cat([position_ids, graph_positions], dim=1)

        if attention_mask is None and input_ids is not None:
            attention_mask = torch.ones_like(input_ids)
        if graph_attention_mask is None:
            graph_attention_mask = torch.ones(batch_size, graph_length, device=inputs_embeds.device)
        attention_mask = torch.cat([attention_mask, graph_attention_mask], dim=1)

        embedding_output = self.embeddings(
            input_ids=None,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )

        extended_attention_mask = self.get_extended_attention_mask(
            attention_mask, 
            (batch_size, total_length),
            device=inputs_embeds.device
        )

        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None

        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

class RobertaForMaskedLMWithGraph(RobertaForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        self.roberta = RobertaModelWithGraph(config)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        graph_embeds=None,
        graph_attention_mask=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            graph_embeds=graph_embeds,
            graph_attention_mask=graph_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        sequence_output = outputs.last_hidden_state
        pooled_output = outputs.pooler_output
        prediction_scores = self.lm_head(sequence_output)

        text_length = input_ids.size(1)
        loss = None
        if labels is not None:
            text_labels = labels[:, :text_length]
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                prediction_scores[:, :text_length, :].reshape(-1, self.config.vocab_size),
                text_labels.reshape(-1)
            )

        return MaskedLMOutput(
            loss=loss,
            logits=prediction_scores,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )